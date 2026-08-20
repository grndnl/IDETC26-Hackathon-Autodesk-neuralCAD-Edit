from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cadquery as cq
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import (
    XCAFDoc_ColorSurf,
    XCAFDoc_DocumentTool,
)

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.task_loader import load_start_xcaf_inventory
from src.cad_workbench.xcaf_metadata import inspect_start_xcaf


def write_named_colored_step(path: Path) -> None:
    document = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(document.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(document.Main())
    label = shape_tool.AddShape(
        cq.Workplane("XY").box(2, 3, 4).val().wrapped,
        False,
    )
    TDataStd_Name.Set_s(label, TCollection_ExtendedString("Bracket"))
    color_tool.SetColor(
        label,
        Quantity_Color(0.2, 0.4, 0.8, Quantity_TOC_RGB),
        XCAFDoc_ColorSurf,
    )
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    if not writer.Transfer(document) or writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError("failed to create XCAF STEP fixture")


class XcafMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_reads_occurrence_name_color_and_referred_shape_fingerprint(self) -> None:
        step = self.root / "colored.step"
        write_named_colored_step(step)

        records = inspect_start_xcaf(step)

        self.assertTrue(records)
        self.assertTrue(
            any(
                "Bracket" in {item.product_name, item.label_name}
                for item in records
            )
        )
        colored = [item.color_rgb for item in records if item.color_rgb is not None]
        self.assertTrue(colored)
        self.assertAlmostEqual(colored[0][0], 0.2, places=5)
        self.assertAlmostEqual(colored[0][1], 0.4, places=5)
        self.assertAlmostEqual(colored[0][2], 0.8, places=5)
        self.assertTrue(
            any(item.referred_shape_fingerprint is not None for item in records)
        )
        ids = {item.occurrence_id for item in records}
        self.assertEqual(len(ids), len(records))
        self.assertTrue(
            all(
                item.parent_occurrence_id is None
                or item.parent_occurrence_id in ids
                for item in records
            )
        )

    def test_plain_step_yields_partial_inventory_without_claiming_color(self) -> None:
        step = self.root / "plain.step"
        cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(step))

        records = inspect_start_xcaf(step)

        self.assertIsInstance(records, tuple)
        self.assertTrue(records)
        self.assertTrue(all(item.color_rgb is None for item in records))

    def test_unreadable_optional_metadata_returns_empty_inventory(self) -> None:
        step = self.root / "invalid.step"
        step.write_text("not a STEP file", encoding="utf-8")

        self.assertEqual(inspect_start_xcaf(step), ())

    def test_task_loader_and_service_register_start_only_metadata_evidence(self) -> None:
        step = self.root / "colored.step"
        write_named_colored_step(step)
        task = TaskSpec("task", "Inspect.", "edit", "colored", step)
        controller = WorkbenchController.start(
            task,
            self.root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        service = WorkbenchService(controller)
        self.addCleanup(service.close)

        inventory = load_start_xcaf_inventory(task)
        artifact = service.start_metadata_evidence()

        self.assertEqual(len(inventory), len(artifact["occurrences"]))
        self.assertEqual(artifact["evidence_id"], "xcaf-start")
        self.assertEqual(artifact["source_role"], "STARTING_FILE_ONLY")
        self.assertEqual(service.read_evidence("xcaf-start"), artifact)
        self.assertTrue(
            (controller.store.root / "evidence/xcaf/start.json").is_file()
        )
        self.assertTrue(
            all("solid_indices" not in item for item in artifact["occurrences"])
        )

        path = controller.store.root / "evidence/xcaf/start.json"
        path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            service.read_evidence("xcaf-start")

    def test_edit_decision_accepts_registered_request_and_xcaf_evidence(self) -> None:
        step = self.root / "colored.step"
        write_named_colored_step(step)
        task = TaskSpec(
            "task", "Remove the colliding handle.", "edit", "colored", step
        )
        controller = WorkbenchController.start(
            task,
            self.root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        service = WorkbenchService(controller)
        self.addCleanup(service.close)
        service.start_metadata_evidence()

        registered = service.record_edit_decision(
            {
                "target": "the colliding handle",
                "operation": "remove",
                "parameters": [],
                "placement": None,
                "orientation": None,
                "extent": "one handle component",
                "feature_count": 1,
                "preservation": ["preserve the coffeepot and machine"],
                "material_choices": [],
                "evidence_ids": ["request-text", "xcaf-start", "s-000000"],
                "limitations": [],
            }
        )

        decision = service.edit_decisions.read(registered["revision_id"])
        self.assertEqual(
            decision.evidence_ids,
            ("request-text", "xcaf-start", "s-000000"),
        )

    def test_edit_decision_rejects_evidence_absent_from_registry(self) -> None:
        step = self.root / "plain.step"
        cq.exporters.export(cq.Workplane("XY").box(1, 1, 1), str(step))
        task = TaskSpec("task", "Edit the box.", "edit", "plain", step)
        controller = WorkbenchController.start(
            task,
            self.root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        service = WorkbenchService(controller)
        self.addCleanup(service.close)

        with self.assertRaisesRegex(
            ValueError, "evidence ID 'some-file.png' is not registered"
        ):
            service.record_edit_decision(
                {
                    "target": "the box",
                    "operation": "edit",
                    "parameters": [],
                    "placement": None,
                    "orientation": None,
                    "extent": None,
                    "feature_count": None,
                    "preservation": [],
                    "material_choices": [],
                    "evidence_ids": ["some-file.png"],
                    "limitations": [],
                }
            )


if __name__ == "__main__":
    unittest.main()
