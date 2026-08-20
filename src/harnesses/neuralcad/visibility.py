"""Source-geometry occlusion checks for marker evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import cadquery as cq
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector  # ty: ignore[unresolved-import]
from OCP.TopoDS import TopoDS_Face  # ty: ignore[unresolved-import]
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt  # ty: ignore[unresolved-import]

from .models import Vector3
from .observer import _shape_records

VisibilityStatus = Literal["visible", "occluded", "no_intersection"]


@dataclass(frozen=True)
class VisibilityEvidence:
    """One ray-tested visibility decision for a source feature witness."""

    status: VisibilityStatus
    visible: bool
    occlusion_distance_mm: float | None


class GeometryVisibility:
    """Resolve whether source feature witnesses are visible from a view direction."""

    def __init__(self, step_path: Path) -> None:
        imported = cq.importers.importStep(str(step_path.expanduser().resolve())).val()
        if not isinstance(imported, cq.Shape):
            raise TypeError("Expected a CadQuery shape for visibility testing")
        self._root = imported
        self._shapes: dict[str, tuple[str, cq.Shape]] = {}
        for kind, shapes in (
            ("solid", list(imported.Solids())),
            ("face", list(imported.Faces())),
            ("edge", list(imported.Edges())),
        ):
            self._shapes.update(
                (handle, (kind, cast(cq.Shape, shape)))
                for handle, _, shape in _shape_records(kind, shapes)
            )
        box = imported.BoundingBox()
        diagonal = math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)
        self._ray_offset_mm = max(10.0, diagonal * 2.0)
        self._tolerance_mm = max(1e-4, diagonal * 1e-6)

    def assess(
        self,
        handle: str,
        witness_xyz_mm: Vector3,
        view_direction_xyz: Vector3,
    ) -> VisibilityEvidence:
        """Return visibility along an orthographic eye-to-target ray."""

        kind, target = self._shapes[handle]
        direction = _unit(view_direction_xyz)
        origin = tuple(
            coordinate - self._ray_offset_mm * component
            for coordinate, component in zip(
                witness_xyz_mm,
                direction,
                strict=True,
            )
        )
        intersector = IntCurvesFace_ShapeIntersector()
        intersector.Load(self._root.wrapped, self._tolerance_mm)
        intersector.Perform(
            gp_Lin(gp_Pnt(*origin), gp_Dir(*direction)),
            0.0,
            self._ray_offset_mm * 2.0,
        )
        if intersector.NbPnt() == 0:
            return VisibilityEvidence(
                status="no_intersection",
                visible=False,
                occlusion_distance_mm=None,
            )
        first_parameter = float(intersector.WParameter(1))
        gap = self._ray_offset_mm - first_parameter
        first_face = intersector.Face(1)
        visible = self._first_hit_belongs_to_target(
            kind,
            target,
            first_face,
            gap,
        )
        return VisibilityEvidence(
            status="visible" if visible else "occluded",
            visible=visible,
            occlusion_distance_mm=(0.0 if visible else round(max(0.0, gap), 6)),
        )

    def _first_hit_belongs_to_target(
        self,
        kind: str,
        target: cq.Shape,
        first_face: TopoDS_Face,
        gap_mm: float,
    ) -> bool:
        if kind == "face":
            return bool(first_face.IsSame(target.wrapped))
        if kind == "solid":
            return any(
                first_face.IsSame(cast(cq.Shape, face).wrapped)
                for face in target.Faces()
            )
        return abs(gap_mm) <= self._tolerance_mm


def _unit(vector: Vector3) -> Vector3:
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude <= 1e-12:
        raise ValueError("View direction must be non-zero")
    return (
        vector[0] / magnitude,
        vector[1] / magnitude,
        vector[2] / magnitude,
    )
