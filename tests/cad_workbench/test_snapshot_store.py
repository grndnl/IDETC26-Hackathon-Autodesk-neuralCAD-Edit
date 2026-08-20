from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.artifacts import SnapshotStore
from src.cad_workbench.contracts import (
    ShapeSummary,
    TaskSpec,
    ValidationReport,
    WorkbenchFailure,
)


class SnapshotStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.start_step = self.root / "source.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.start_step))
        self.case_root = self.root / "case"
        self.task = TaskSpec(
            task_id="task-1",
            request_text="Move the box.",
            request_type="edit",
            source_name="box",
            start_step=self.start_step,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_initialize_captures_immutable_start_snapshot(self) -> None:
        source_bytes = self.start_step.read_bytes()

        store = SnapshotStore.initialize(self.task, self.case_root)

        self.assertEqual(store.current.snapshot_id, "s-000000")
        self.assertIsNone(store.current.parent_snapshot_id)
        self.assertTrue(store.current.validation.is_valid)
        self.assertEqual(store.current.step_path.read_bytes(), source_bytes)
        self.assertEqual(
            json.loads((self.case_root / "manifest.json").read_text())["task"]["task_id"],
            "task-1",
        )
        self.assertTrue((self.case_root / "snapshots/s-000000/record.json").is_file())
        self.assertEqual(len((self.case_root / "events.jsonl").read_text().splitlines()), 1)

    def test_initialize_refuses_to_overwrite_existing_case(self) -> None:
        SnapshotStore.initialize(self.task, self.case_root)

        with self.assertRaisesRegex(WorkbenchFailure, "artifact_exists"):
            SnapshotStore.initialize(self.task, self.case_root)

    def test_initialize_records_an_importable_inherited_brep_warning(self) -> None:
        summary = ShapeSummary(
            body_count=1,
            solid_count=1,
            face_count=6,
            edge_count=12,
            vertex_count=8,
            volume=6000.0,
            center=(0.0, 0.0, 0.0),
            bounds=(-5.0, -10.0, -15.0, 5.0, 10.0, 15.0),
        )
        warning = ValidationReport(
            is_valid=False,
            can_import=True,
            has_finite_geometry=True,
            has_solid=True,
            issues=("BRepCheck_Analyzer reported invalid geometry",),
            brep_issue_counts=(("face:BRepCheck_IntersectingWires", 1),),
        )

        def copy_step(source: Path, destination: Path, **_kwargs: object) -> None:
            destination.write_bytes(Path(source).read_bytes())

        with patch(
            "src.cad_workbench.artifacts.inspect_step",
            return_value=(summary, warning),
        ), patch(
            "src.cad_workbench.artifacts.write_normalized_step",
            side_effect=copy_step,
        ):
            store = SnapshotStore.initialize(self.task, self.case_root)

        self.assertFalse(store.current.validation.is_valid)
        self.assertEqual(
            store.current.validation.brep_issue_counts,
            (("face:BRepCheck_IntersectingWires", 1),),
        )
        event = json.loads((self.case_root / "events.jsonl").read_text())
        self.assertTrue(event["inherited_structural_warning"])

    def test_initialize_normalizes_empty_assembly_child_for_model_input(self) -> None:
        fixture = Path(__file__).with_name("fixtures") / "compound_with_empty_child.step"
        task = TaskSpec(
            task_id="empty-child",
            request_text="Inspect the box.",
            request_type="edit",
            source_name="assembly",
            start_step=fixture,
        )

        store = SnapshotStore.initialize(task, self.case_root)
        imported = cq.importers.importStep(str(store.current.step_path)).val()

        self.assertEqual(len(imported.Solids()), 1)
        self.assertAlmostEqual(imported.Center().x, 0.0)
        self.assertNotEqual(store.current.step_path.read_bytes(), fixture.read_bytes())

    def test_snapshot_read_detects_step_or_record_tampering(self) -> None:
        store = SnapshotStore.initialize(self.task, self.case_root)
        step_path = store.current.step_path
        original_step = step_path.read_bytes()
        step_path.write_bytes(b"tampered")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            store.snapshot("s-000000")

        step_path.write_bytes(original_step)
        record_path = self.case_root / "snapshots/s-000000/record.json"
        record_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            store.snapshot("s-000000")

    def test_event_append_detects_non_parent_mutation(self) -> None:
        store = SnapshotStore.initialize(self.task, self.case_root)
        events_path = self.case_root / "events.jsonl"
        events_path.write_text("tampered\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            store.append_event({"kind": "should_not_append"})

    def test_accept_step_creates_new_snapshot_without_changing_parent(self) -> None:
        store = SnapshotStore.initialize(self.task, self.case_root)
        parent_bytes = store.current.step_path.read_bytes()
        candidate = self.root / "candidate.step"
        cq.exporters.export(
            cq.Workplane("XY").box(10, 20, 30).translate((5, 0, 0)),
            str(candidate),
        )

        accepted = store.accept_step(
            candidate,
            parent_snapshot_id="s-000000",
            producer_trial_id="t-000000",
        )

        self.assertEqual(accepted.snapshot_id, "s-000001")
        self.assertEqual(accepted.parent_snapshot_id, "s-000000")
        self.assertEqual(accepted.producer_trial_id, "t-000000")
        self.assertEqual(store.current.snapshot_id, "s-000001")
        self.assertEqual(
            store.snapshot("s-000000").step_path.read_bytes(), parent_bytes
        )
        self.assertEqual(accepted.summary.center, (5.0, 0.0, 0.0))

    def test_accept_step_rejects_unknown_parent(self) -> None:
        store = SnapshotStore.initialize(self.task, self.case_root)

        with self.assertRaisesRegex(WorkbenchFailure, "unknown_snapshot"):
            store.accept_step(
                self.start_step,
                parent_snapshot_id="s-999999",
                producer_trial_id="t-000000",
            )


if __name__ == "__main__":
    unittest.main()
