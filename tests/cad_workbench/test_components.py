from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.components import ComponentIndex
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.geometry import GeometryService, SnapshotGeometryIndex


class ComponentIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def controller_for(self, name: str, solids: list[object]) -> WorkbenchController:
        step = self.root / f"{name}.step"
        cq.exporters.export(cq.Compound.makeCompound(solids), str(step))
        return WorkbenchController.start(
            TaskSpec(name, "Inspect components.", "edit", name, step),
            self.root / f"{name}-case",
            python_executable=Path(__import__("sys").executable),
        )

    @staticmethod
    def boxes(offsets: list[tuple[float, float, float]]) -> list[object]:
        return [
            cq.Workplane("XY").box(2, 2, 2).translate(offset).val()
            for offset in offsets
        ]

    def test_touching_and_separated_solids_form_expected_connected_sets(self) -> None:
        controller = self.controller_for(
            "connectivity", self.boxes([(0, 0, 0), (2, 0, 0), (8, 0, 0)])
        )
        records = GeometryService(controller).components()
        solids = [item for item in records if item.kind == "SOLID"]
        sets = [item for item in records if item.kind == "CONNECTED_SET"]

        self.assertEqual([item.solid_indices for item in solids], [(0,), (1,), (2,)])
        self.assertEqual(
            [item.solid_indices for item in sets], [(0, 1), (2,)]
        )
        self.assertFalse(solids[0].isolated)
        self.assertFalse(solids[1].isolated)
        self.assertTrue(solids[2].isolated)
        self.assertEqual(sets[0].volume, 16.0)
        self.assertEqual(sets[1].bounds, (7.0, -1.0, -1.0, 9.0, 1.0, 1.0))

    def test_nested_solids_record_directional_containment(self) -> None:
        outer = cq.Workplane("XY").box(10, 10, 10).val()
        inner = cq.Workplane("XY").box(2, 2, 2).val()
        controller = self.controller_for("nested", [outer, inner])

        solids = [
            item
            for item in GeometryService(controller).components()
            if item.kind == "SOLID"
        ]
        by_volume = {item.volume: item for item in solids}

        self.assertEqual(by_volume[8.0].contained_by, (by_volume[1000.0].component_id,))
        self.assertEqual(by_volume[1000.0].contains, (by_volume[8.0].component_id,))
        self.assertFalse(by_volume[8.0].isolated)
        self.assertFalse(by_volume[1000.0].isolated)

    def test_identical_repeated_solids_keep_distinct_within_snapshot_ids(self) -> None:
        controller = self.controller_for("repeated", self.boxes([(0, 0, 0), (0, 0, 0)]))

        records = GeometryService(controller).components()
        solids = [item for item in records if item.kind == "SOLID"]
        sets = [item for item in records if item.kind == "CONNECTED_SET"]

        self.assertEqual(len(solids), 2)
        self.assertEqual(len({item.component_id for item in solids}), 2)
        self.assertEqual([item.solid_indices for item in solids], [(0,), (1,)])
        self.assertEqual([item.solid_indices for item in sets], [(0, 1)])

    def test_component_index_rejects_cross_snapshot_body_handle(self) -> None:
        controller = self.controller_for("snapshot", self.boxes([(0, 0, 0)]))
        historical = SnapshotGeometryIndex(controller.current)
        old_body = historical.entities("body")[0]
        controller.keep(controller.try_action("translate", vector=(1, 0, 0)).trial_id)
        current = SnapshotGeometryIndex(controller.current)

        with self.assertRaisesRegex(WorkbenchFailure, "stale_selection"):
            ComponentIndex(
                controller.current,
                tuple(current.entity(item) for item in current.entities("body")),
            ).solid_component(old_body)

    def test_many_separated_solids_use_bounding_box_broad_phase(self) -> None:
        controller = self.controller_for(
            "many",
            self.boxes([(float(index * 4), 0, 0) for index in range(60)]),
        )
        geometry = GeometryService(controller)

        started = time.monotonic()
        records = geometry.components()
        elapsed = time.monotonic() - started

        self.assertEqual(
            len([item for item in records if item.kind == "CONNECTED_SET"]), 60
        )
        self.assertLess(elapsed, 3.0)

    def test_service_registers_immutable_component_evidence(self) -> None:
        controller = self.controller_for("evidence", self.boxes([(0, 0, 0)]))
        service = WorkbenchService(controller)
        self.addCleanup(service.close)

        artifact = service.component_evidence()

        self.assertEqual(artifact["evidence_id"], "co-s-000000")
        self.assertEqual(artifact["grade"], "KERNEL")
        self.assertEqual(service.read_evidence("co-s-000000"), artifact)
        self.assertNotIn("product_name", artifact["components"][0])
        self.assertTrue(
            (controller.store.root / "evidence/components/s-000000.json").is_file()
        )

        path = controller.store.root / "evidence/components/s-000000.json"
        path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            service.read_evidence("co-s-000000")

    def test_service_bounds_component_classification_in_a_killable_process(self) -> None:
        controller = self.controller_for("bounded", self.boxes([(0, 0, 0)]))
        service = WorkbenchService(controller)
        self.addCleanup(service.close)

        with self.assertRaises(WorkbenchFailure) as caught:
            service.component_evidence(operation_timeout_seconds=0.001)

        self.assertEqual(caught.exception.code, "component_inventory_timeout")
        self.assertEqual(service.dispatch("case_summary", (), {})["solid_count"], 1)
        self.assertFalse(
            (controller.store.root / "evidence/components/s-000000.json").exists()
        )

    def test_bounded_component_classification_registers_normal_evidence(self) -> None:
        controller = self.controller_for("bounded-success", self.boxes([(0, 0, 0)]))
        service = WorkbenchService(controller)
        self.addCleanup(service.close)

        artifact = service.component_evidence(operation_timeout_seconds=10.0)

        self.assertEqual(artifact["evidence_id"], "co-s-000000")
        self.assertEqual(
            [item["kind"] for item in artifact["components"]],
            ["SOLID", "CONNECTED_SET"],
        )
        self.assertEqual(service.read_evidence("co-s-000000"), artifact)


if __name__ == "__main__":
    unittest.main()
