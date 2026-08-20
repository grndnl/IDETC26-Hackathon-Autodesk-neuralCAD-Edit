from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.clause_verifier import (
    verify_clause,
    write_clause_report,
)
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.request_contract import RequestClause


def evidence(
    evidence_id: str,
    *,
    grade: str,
    candidate: str | None,
    observation_type: str,
    clause_ids: tuple[str, ...],
    **fields: object,
) -> dict[str, object]:
    payload = {
        "evidence_id": evidence_id,
        "grade": grade,
        "candidate_snapshot_id": candidate,
        "observation_type": observation_type,
        "clause_ids": list(clause_ids),
        **fields,
    }
    content = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "registered": True,
        "content_sha256": hashlib.sha256(content).hexdigest(),
        "payload": payload,
    }


class ClauseVerifierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = SimpleNamespace(snapshot_id="s-000002")
        self.dimension = RequestClause(
            "c-dimension",
            "REQUEST",
            0,
            9,
            "3 mm hole",
            "DIMENSION_VALUE",
            "hole diameter is 3 mm",
            "GEOMETRY_CHANGING",
        )

    def test_wrong_candidate_kernel_measurement_is_unknown(self) -> None:
        record = evidence(
            "m-1",
            grade="KERNEL",
            candidate="s-000001",
            observation_type="deterministic_clause_check",
            clause_ids=(self.dimension.clause_id,),
            measured_subject="hole diameter",
            measured_value=3.0,
            expected_value=3.0,
            agrees_with_clause=True,
        )

        check = verify_clause(self.dimension, self.candidate, (record,))

        self.assertEqual(check.result, "UNKNOWN")
        self.assertIn("wrong candidate", " ".join(check.limitations))

    def test_unrelated_render_is_unknown(self) -> None:
        record = evidence(
            "r-1",
            grade="ARTIFACT",
            candidate="s-000002",
            observation_type="render",
            clause_ids=(),
            view="top",
        )

        check = verify_clause(self.dimension, self.candidate, (record,))

        self.assertEqual(check.result, "UNKNOWN")
        self.assertIn("not linked", " ".join(check.limitations))

    def test_model_prose_cannot_pass_explicit_dimension(self) -> None:
        record = evidence(
            "cr-1",
            grade="MODEL_JUDGMENT",
            candidate="s-000002",
            observation_type="critic_judgment",
            clause_ids=(self.dimension.clause_id,),
            claim="The hole looks about 3 mm.",
        )

        check = verify_clause(self.dimension, self.candidate, (record,))

        self.assertEqual(check.result, "UNKNOWN")
        self.assertIn("deterministic", " ".join(check.limitations))

    def test_exact_candidate_dimension_check_passes_or_fails(self) -> None:
        base = {
            "grade": "KERNEL",
            "candidate": "s-000002",
            "observation_type": "deterministic_clause_check",
            "clause_ids": (self.dimension.clause_id,),
            "measured_subject": "hole diameter",
            "measured_value": 3.0,
            "expected_value": 3.0,
        }
        passing = evidence("m-pass", agrees_with_clause=True, **base)
        failing = evidence("m-fail", agrees_with_clause=False, **base)

        passed = verify_clause(self.dimension, self.candidate, (passing,))
        failed = verify_clause(self.dimension, self.candidate, (failing,))

        self.assertEqual(passed.result, "PASS")
        self.assertEqual(failed.result, "FAIL")
        self.assertEqual(passed.evidence_ids, ("m-pass",))

    def test_source_xcaf_fact_supports_relevant_assembly_clause(self) -> None:
        clause = RequestClause(
            "c-assembly",
            "REQUEST",
            0,
            9,
            "move part",
            "ASSEMBLY_RELATIONSHIP",
            "move the bracket component",
            "GEOMETRY_CHANGING",
        )
        record = evidence(
            "xcaf-1",
            grade="ARTIFACT",
            candidate="s-000002",
            observation_type="source_xcaf_fact",
            clause_ids=(clause.clause_id,),
            component_id="part-7",
            relationship="child_of:assembly-1",
        )

        check = verify_clause(clause, self.candidate, (record,))

        self.assertEqual(check.result, "SUPPORTED")
        self.assertEqual(check.authority, "ARTIFACT")

    def test_preservation_delta_is_deterministic(self) -> None:
        clause = RequestClause.preservation_default()
        preserved = evidence(
            "delta-pass",
            grade="KERNEL",
            candidate="s-000002",
            observation_type="preservation_delta",
            clause_ids=(clause.clause_id,),
            measured_subject="geometry outside requested scope",
            measured_value=0,
            expected_value=0,
            agrees_with_clause=True,
        )
        changed = evidence(
            "delta-fail",
            grade="KERNEL",
            candidate="s-000002",
            observation_type="preservation_delta",
            clause_ids=(clause.clause_id,),
            measured_subject="geometry outside requested scope",
            measured_value=2,
            expected_value=0,
            agrees_with_clause=False,
        )

        self.assertEqual(
            verify_clause(clause, self.candidate, (preserved,)).result, "PASS"
        )
        self.assertEqual(
            verify_clause(clause, self.candidate, (changed,)).result, "FAIL"
        )

    def test_tampered_payload_is_not_accepted(self) -> None:
        record = evidence(
            "m-1",
            grade="KERNEL",
            candidate="s-000002",
            observation_type="deterministic_clause_check",
            clause_ids=(self.dimension.clause_id,),
            measured_subject="hole diameter",
            measured_value=3.0,
            expected_value=3.0,
            agrees_with_clause=True,
        )
        record["payload"]["measured_value"] = 8.0

        check = verify_clause(self.dimension, self.candidate, (record,))

        self.assertEqual(check.result, "UNKNOWN")
        self.assertIn("hash", " ".join(check.limitations))

    def test_report_is_create_only_and_candidate_bound(self) -> None:
        record = evidence(
            "m-1",
            grade="KERNEL",
            candidate="s-000002",
            observation_type="deterministic_clause_check",
            clause_ids=(self.dimension.clause_id,),
            measured_subject="hole diameter",
            measured_value=3.0,
            expected_value=3.0,
            agrees_with_clause=True,
        )
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = write_clause_report(
                root, (self.dimension,), self.candidate, (record,)
            )
            repeated = write_clause_report(
                root, (self.dimension,), self.candidate, (record,)
            )
            with self.assertRaisesRegex(WorkbenchFailure, "clause_report_exists"):
                write_clause_report(root, (self.dimension,), self.candidate, ())

            path = root / "request/contract/shadow/checks/s-000002.json"
            self.assertEqual(first, repeated)
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())["candidate_snapshot_id"], "s-000002")

    def test_service_exposes_checks_in_combined_shadow_view_and_persists_on_request(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            controller = WorkbenchController.start(
                TaskSpec("task", "Add a hole.", "edit", "box", step),
                root / "case",
                python_executable=Path(__import__("sys").executable),
            )
            service = WorkbenchService(controller, run_mode="strict")
            self.addCleanup(service.close)

            projection = service.shadow_contract_projection()
            report = service.write_shadow_clause_report()

            self.assertEqual(
                len(projection["clause_checks"]), len(projection["active_clauses"])
            )
            self.assertTrue(
                all(item["result"] == "UNKNOWN" for item in projection["clause_checks"])
            )
            self.assertEqual(report["candidate_snapshot_id"], "s-000000")
            self.assertTrue(report["authoritative"])
            self.assertTrue(
                (
                    root
                    / "case/request/contract/shadow/checks/s-000000.json"
                ).is_file()
            )

    def test_service_projection_binds_obligations_and_checks_to_requested_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            controller = WorkbenchController.start(
                TaskSpec("task", "Add a hole.", "edit", "box", step),
                root / "case",
                python_executable=Path(__import__("sys").executable),
            )
            first = controller.keep(controller.try_action("noop_probe").trial_id)
            second = controller.keep(controller.try_action("noop_probe").trial_id)
            service = WorkbenchService(controller, run_mode="strict")
            self.addCleanup(service.close)

            historical = service.shadow_contract_projection(first.snapshot_id)

            self.assertEqual(controller.current.snapshot_id, second.snapshot_id)
            self.assertTrue(historical["obligations"])
            self.assertTrue(
                all(
                    item["candidate_snapshot_id"] == first.snapshot_id
                    for item in historical["obligations"]
                )
            )
            self.assertTrue(
                all(
                    item["candidate_snapshot_id"] == first.snapshot_id
                    for item in historical["clause_checks"]
                )
            )


if __name__ == "__main__":
    unittest.main()
