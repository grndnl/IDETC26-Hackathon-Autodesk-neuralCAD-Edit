"""Read-only product-occurrence and display metadata from a starting STEP."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from OCP.BRepTools import BRepTools
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopTools import TopTools_FormatVersion_VERSION_1
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
from OCP.XCAFPrs import (
    XCAFPrs_DocumentExplorer,
    XCAFPrs_DocumentExplorerFlags_None,
)


def _number(value: float) -> float:
    rounded = round(float(value), 9)
    return 0.0 if abs(rounded) < 1e-9 else rounded


@dataclass(frozen=True, slots=True)
class XcafOccurrenceRecord:
    occurrence_id: str
    parent_occurrence_id: str | None
    product_name: str | None
    label_name: str | None
    color_rgb: tuple[float, float, float] | None
    referred_shape_fingerprint: str | None

    def to_data(self) -> dict[str, object]:
        return {
            "occurrence_id": self.occurrence_id,
            "parent_occurrence_id": self.parent_occurrence_id,
            "product_name": self.product_name,
            "label_name": self.label_name,
            "color_rgb": None if self.color_rgb is None else list(self.color_rgb),
            "referred_shape_fingerprint": self.referred_shape_fingerprint,
        }


def inspect_start_xcaf(step_path: Path) -> tuple[XcafOccurrenceRecord, ...]:
    """Return optional source metadata without affecting geometric STEP intake."""

    path = Path(step_path).resolve()
    if not path.is_file():
        return ()
    try:
        document = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
        reader = STEPCAFControl_Reader()
        reader.SetNameMode(True)
        reader.SetColorMode(True)
        reader.SetLayerMode(True)
        reader.SetPropsMode(True)
        if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(
            document
        ):
            return ()
        shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
        roots = TDF_LabelSequence()
        shape_tool.GetFreeShapes(roots)
        explorer = XCAFPrs_DocumentExplorer()
        explorer.Init(
            document,
            roots,
            XCAFPrs_DocumentExplorerFlags_None,
        )
        records: list[XcafOccurrenceRecord] = []
        parent_at_depth: dict[int, str] = {}
        seen_ids: set[str] = set()
        while explorer.More():
            depth = int(explorer.CurrentDepth())
            node = explorer.Current()
            occurrence_id = node.Id.ToCString().rstrip(".")
            if not occurrence_id or occurrence_id in seen_ids:
                occurrence_id = f"occurrence-{len(records):06d}"
            seen_ids.add(occurrence_id)
            parent_id = parent_at_depth.get(depth - 1) if depth else None
            parent_at_depth[depth] = occurrence_id
            for stale_depth in tuple(parent_at_depth):
                if stale_depth > depth:
                    del parent_at_depth[stale_depth]

            label = node.Label
            referred = node.RefLabel
            shape_label = referred if not referred.IsNull() else label
            style = node.Style
            color = None
            if style.IsSetColorSurf():
                value = style.GetColorSurf()
                color = (
                    _number(value.Red()),
                    _number(value.Green()),
                    _number(value.Blue()),
                )
            elif style.IsSetColorCurv():
                value = style.GetColorCurv()
                color = (
                    _number(value.Red()),
                    _number(value.Green()),
                    _number(value.Blue()),
                )
            records.append(
                XcafOccurrenceRecord(
                    occurrence_id=occurrence_id,
                    parent_occurrence_id=parent_id,
                    product_name=_label_name(shape_label),
                    label_name=_label_name(label),
                    color_rgb=color,
                    referred_shape_fingerprint=_shape_fingerprint(
                        shape_tool, shape_label
                    ),
                )
            )
            explorer.Next()
        return tuple(records)
    except Exception:
        return ()


def _label_name(label: TDF_Label) -> str | None:
    if label.IsNull():
        return None
    attribute = TDataStd_Name()
    if not label.FindAttribute(TDataStd_Name.GetID_s(), attribute):
        return None
    value = attribute.Get().ToExtString().strip()
    return value or None


def _shape_fingerprint(
    shape_tool: XCAFDoc_ShapeTool, label: TDF_Label
) -> str | None:
    if label.IsNull():
        return None
    shape = shape_tool.GetShape_s(label)
    if shape.IsNull():
        return None
    stream = io.BytesIO()
    BRepTools.Write_s(
        shape,
        stream,
        False,
        False,
        TopTools_FormatVersion_VERSION_1,
    )
    return hashlib.sha256(stream.getvalue()).hexdigest()
