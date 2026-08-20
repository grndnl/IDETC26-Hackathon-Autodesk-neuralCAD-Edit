from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.actions import action_catalog
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, TrialRecord, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.operation_receipts import (
    OperationReceiptStore,
    prepare_physical_action,
)
from src.cad_workbench.start_context import UnitContext


class PhysicalActionAndReceiptTests(unittest.TestCase):
    def test_minimal_action_catalog_uses_physical_length_parameters(self) -> None:
        chamfer = next(
            item for item in action_catalog(physical_units=True)
            if item["name"] == "chamfer"
        )
        translate = next(
            item for item in action_catalog(physical_units=True)
            if item["name"] == "translate"
        )

        self.assertEqual(chamfer["required_parameters"], ["edges", "distance_mm"])
        self.assertEqual(translate["required_parameters"], ["vector_mm"])
        self.assertIn("physical millimetres", chamfer["parameters"]["distance_mm"])

    def test_typed_chamfer_receipt_binds_physical_value_targets_and_candidate(self) -> None:
        self.assertIsNotNone(
            importlib.util.find_spec("src.cad_workbench.operation_receipts"),
            "operation-receipt module must exist",
        )
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(10, 10, 10), str(start))
            task = TaskSpec(
                "receipt-task",
                "Add a 0.2 mm chamfer to the selected edge.",
                "edit",
                "box.step",
                start,
            )
            controller = WorkbenchController.start(
                task,
                root / "case",
                python_executable=Path(__import__("sys").executable),
            )
            service = WorkbenchService(
                controller,
                run_mode="strict",
                architecture_profile="minimal_adaptive",
            )
            self.addCleanup(service.close)
            service.record_edit_decision(
                {
                    "target": "one selected box edge",
                    "operation": "chamfer",
                    "parameters": ["distance=0.2 mm"],
                    "placement": None,
                    "orientation": None,
                    "extent": "selected edge",
                    "feature_count": 1,
                    "preservation": ["preserve unrelated geometry"],
                    "material_choices": [],
                    "evidence_ids": ["s-000000"],
                    "limitations": [],
                }
            )
            edge = service.geometry.entities("edge")[0]

            trial = service._try_action(
                "chamfer",
                edges=[edge],
                distance_mm=0.2,
            )

            self.assertEqual(trial.status, "validated")
            trial_receipt = service.read_evidence("or-t-000000")
            self.assertEqual(trial_receipt["base_snapshot_id"], "s-000000")
            self.assertEqual(trial_receipt["trial_id"], "t-000000")
            self.assertEqual(
                trial_receipt["requested_physical_parameters"],
                {"distance_mm": 0.2},
            )
            self.assertEqual(
                trial_receipt["kernel_parameters"],
                {"distance": 0.2},
            )
            self.assertEqual(trial_receipt["target_handles"][0]["entity_kind"], "edge")
            source = (root / "case/trials/t-000000/source.py").read_text()
            self.assertIn(".chamfer(0.2)", source)

            accepted = service.keep_trial(trial.trial_id)
            candidate_receipt = service.operation_receipt_for_candidate(
                accepted.snapshot_id
            )

            self.assertEqual(candidate_receipt["receipt_id"], "or-s-000001")
            self.assertEqual(candidate_receipt["candidate_snapshot_id"], "s-000001")
            self.assertEqual(candidate_receipt["trial_receipt_id"], "or-t-000000")
            self.assertEqual(
                candidate_receipt["unit_context"],
                {
                    "geometry_backend": "CadQuery/OCC",
                    "kernel_length_unit": "millimetre",
                },
            )

    def test_centimetre_source_declaration_does_not_shrink_kernel_distance(self) -> None:
        plan = prepare_physical_action(
            "translate",
            {"vector_mm": [2.0, 0.0, 0.0]},
            snapshot_id="s-000000",
            unit_context=UnitContext(
                "centimetre", 10.0, "radian", "steradian", None
            ),
        )

        self.assertEqual(
            plan.requested_physical_parameters,
            {"vector_mm": [2.0, 0.0, 0.0]},
        )
        self.assertEqual(plan.kernel_parameters, {"vector": [2.0, 0.0, 0.0]})
        self.assertIn("translate((2.0, 0.0, 0.0))", plan.source)

    def test_trial_binding_is_exact_and_candidate_rebinding_cites_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            trial_dir = root / "trials/t-000000"
            trial_dir.mkdir(parents=True)
            candidate = trial_dir / "candidate.step"
            candidate.write_bytes(b"immutable candidate bytes")
            candidate_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
            unit_context = UnitContext(
                "millimetre", 1.0, "radian", "steradian", None
            )
            plan = prepare_physical_action(
                "translate",
                {"vector_mm": [2.0, 0.0, -1.0]},
                snapshot_id="s-000000",
                unit_context=unit_context,
            )
            trial = TrialRecord(
                "t-000000",
                "task-1",
                "s-000000",
                "validated",
                candidate,
                None,
                candidate_sha256=candidate_sha256,
            )
            store = OperationReceiptStore(root)
            receipt = store.record_trial(plan, trial)

            facts_sha256 = "f" * 64
            binding = store.bind_trial_context(
                trial.trial_id,
                facts_sha256,
                candidate_sha256,
            )

            self.assertEqual(binding["authority"], "typed-operation-trial-binding-v1")
            self.assertEqual(binding["trial_receipt_id"], receipt["receipt_id"])
            self.assertEqual(binding["request_facts_sha256"], facts_sha256)
            self.assertEqual(binding["candidate_sha256"], candidate_sha256)
            self.assertEqual(
                store.verify_trial_binding(
                    binding,
                    trial_id=trial.trial_id,
                    request_facts_sha256=facts_sha256,
                    candidate_sha256=candidate_sha256,
                    unit_context=unit_context.to_agent_data(),
                ),
                "CONSISTENT",
            )

            snapshot_dir = root / "snapshots/s-000001"
            snapshot_dir.mkdir(parents=True)
            candidate_receipt = store.bind_candidate(
                trial.trial_id,
                "s-000001",
                trial_binding_id=binding["binding_id"],
            )
            self.assertEqual(
                candidate_receipt["trial_binding_id"], binding["binding_id"]
            )
            self.assertEqual(
                candidate_receipt["trial_binding_sha256"],
                hashlib.sha256(
                    (trial_dir / "operation_receipt_binding.json").read_bytes()
                ).hexdigest(),
            )

    def test_trial_binding_rejects_stale_geometry_facts_units_and_trial(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            trial_dir = root / "trials/t-000000"
            trial_dir.mkdir(parents=True)
            candidate = trial_dir / "candidate.step"
            candidate.write_bytes(b"candidate-v1")
            candidate_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
            unit_context = UnitContext(
                "millimetre", 1.0, "radian", "steradian", None
            )
            plan = prepare_physical_action(
                "translate",
                {"vector_mm": [1.0, 0.0, 0.0]},
                snapshot_id="s-000000",
                unit_context=unit_context,
            )
            trial = TrialRecord(
                "t-000000",
                "task-1",
                "s-000000",
                "validated",
                candidate,
                None,
                candidate_sha256=candidate_sha256,
            )
            store = OperationReceiptStore(root)
            store.record_trial(plan, trial)
            binding = store.bind_trial_context(
                trial.trial_id, "f" * 64, candidate_sha256
            )

            invalid_cases = (
                {"trial_id": "t-999999"},
                {"request_facts_sha256": "e" * 64},
                {"candidate_sha256": hashlib.sha256(b"candidate-v2").hexdigest()},
                {
                    "unit_context": {
                        "geometry_backend": "CadQuery/OCC",
                        "kernel_length_unit": "centimetre",
                    }
                },
            )
            valid = {
                "trial_id": trial.trial_id,
                "request_facts_sha256": "f" * 64,
                "candidate_sha256": candidate_sha256,
                "unit_context": unit_context.to_agent_data(),
            }
            for override in invalid_cases:
                with self.subTest(override=override):
                    with self.assertRaisesRegex(
                        WorkbenchFailure, "trial operation receipt binding"
                    ):
                        store.verify_trial_binding(
                            binding,
                            **{**valid, **override},
                        )

    def test_missing_typed_receipt_is_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            store = OperationReceiptStore(Path(raw) / "case")
            self.assertIsNone(
                store.bind_trial_context("t-000000", "f" * 64, "c" * 64)
            )
            self.assertEqual(
                store.verify_trial_binding(
                    None,
                    trial_id="t-000000",
                    request_facts_sha256="f" * 64,
                    candidate_sha256="c" * 64,
                    unit_context={
                        "geometry_backend": "CadQuery/OCC",
                        "kernel_length_unit": "millimetre",
                    },
                ),
                "NOT_APPLICABLE",
            )

    def test_receipts_and_bindings_reconstruct_and_bind_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            trial_dir = root / "trials/t-000000"
            trial_dir.mkdir(parents=True)
            candidate = trial_dir / "candidate.step"
            candidate.write_bytes(b"restart-stable-candidate")
            candidate_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
            unit_context = UnitContext(
                "millimetre", 1.0, "radian", "steradian", None
            )
            plan = prepare_physical_action(
                "translate",
                {"vector_mm": [2.0, 0.0, 0.0]},
                snapshot_id="s-000000",
                unit_context=unit_context,
            )
            trial = TrialRecord(
                "t-000000",
                "task-1",
                "s-000000",
                "validated",
                candidate,
                None,
                candidate_sha256=candidate_sha256,
            )
            first = OperationReceiptStore(root)
            receipt = first.record_trial(plan, trial)
            binding = first.ensure_trial_context_binding(
                trial.trial_id, "f" * 64, candidate_sha256
            )

            restarted = OperationReceiptStore(root)

            self.assertEqual(restarted.read(receipt["receipt_id"]), receipt)
            self.assertEqual(restarted.binding_for_trial(trial.trial_id), binding)
            self.assertEqual(
                restarted.ensure_trial_context_binding(
                    trial.trial_id, "f" * 64, candidate_sha256
                ),
                binding,
            )

    def test_restart_detects_tampered_receipt_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "case"
            trial_dir = root / "trials/t-000000"
            trial_dir.mkdir(parents=True)
            candidate = trial_dir / "candidate.step"
            candidate.write_bytes(b"candidate")
            candidate_sha256 = hashlib.sha256(candidate.read_bytes()).hexdigest()
            plan = prepare_physical_action(
                "translate",
                {"vector_mm": [1.0, 0.0, 0.0]},
                snapshot_id="s-000000",
                unit_context=UnitContext(
                    "millimetre", 1.0, "radian", "steradian", None
                ),
            )
            trial = TrialRecord(
                "t-000000",
                "task-1",
                "s-000000",
                "validated",
                candidate,
                None,
                candidate_sha256=candidate_sha256,
            )
            store = OperationReceiptStore(root)
            store.record_trial(plan, trial)
            receipt_path = trial_dir / "operation_receipt.json"
            receipt_path.write_bytes(receipt_path.read_bytes() + b"tampered")

            with self.assertRaisesRegex(
                WorkbenchFailure, "receipt changed after creation"
            ):
                OperationReceiptStore(root)


if __name__ == "__main__":
    unittest.main()
