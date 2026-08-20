from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.minimal_candidate_critic import MinimalCandidateCriticSession
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig, UsageTotals
from src.cad_workbench.run_ledger import RunLedger
from tests.cad_workbench.render_fakes import install_fast_rendering


def _response(response_id: str, payload: dict[str, object]) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=json.dumps(payload),
        output=[],
        usage=SimpleNamespace(
            input_tokens=20,
            output_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _tool_response(
    response_id: str, call_id: str, name: str, arguments: dict[str, object]
) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id=call_id,
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
        usage=SimpleNamespace(
            input_tokens=20,
            output_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _review(
    verdict: str = "FINALIZE",
    *,
    issues: list[dict[str, object]] | None = None,
    receipt_conversion: str = "CONSISTENT",
) -> dict[str, object]:
    return {
        "verdict": verdict,
        "summary": "The exact candidate matches the registered edit decision.",
        "operation_receipt_conversion": receipt_conversion,
        "issues": [] if issues is None else issues,
        "checks": {
            "explicit_dimensions": "PASS",
            "feature_count": "NOT_APPLICABLE",
            "preservation": "PASS",
            "structural_validity": "PASS",
        },
    }


class _Transport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, object]] = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class MinimalCandidateCriticTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("candidate-task", "Move the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(
            self.controller,
            run_mode="strict",
            architecture_profile="minimal_adaptive",
            viewport_size=(64, 64),
        )
        self.config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root,
            task_id=task.task_id,
            config=self.config,
        )

    def tearDown(self) -> None:
        self.service.close()
        self.temp_dir.cleanup()

    def _register_and_keep(self, *, physical_receipt: bool = True) -> tuple[str, str]:
        registered = self.service.record_edit_decision(
            {
                "target": "the sole box body",
                "operation": "translate",
                "parameters": ["vector=(1,0,0)"],
                "placement": "one unit along +X",
                "orientation": None,
                "extent": "whole body",
                "feature_count": None,
                "preservation": ["preserve shape and topology"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
        )
        trial = (
            self.service._try_action("translate", vector_mm=(1, 0, 0))
            if physical_receipt
            else self.service._try_action("translate", vector=(1, 0, 0))
        )
        accepted = self.service.keep_trial(trial.trial_id)
        current = self.service.edit_decisions.read()
        self.assertEqual(registered["revision_id"], "d-000000")
        self.assertEqual(current.candidate_snapshot_id, accepted.snapshot_id)
        return accepted.snapshot_id, "d-000001"

    def test_candidate_creation_requires_a_canonical_decision(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "edit_decision_missing"):
            self.service._try_action("noop_probe")

    def test_starting_snapshot_cannot_finalize_as_an_edited_candidate(self) -> None:
        self.service.record_edit_decision(
            {
                "target": "the sole box body",
                "operation": "translate",
                "parameters": ["vector=(1,0,0)"],
                "placement": "one unit along +X",
                "orientation": None,
                "extent": "whole body",
                "feature_count": None,
                "preservation": ["preserve shape and topology"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
        )

        with self.assertRaisesRegex(WorkbenchFailure, "no_valid_candidate"):
            self.service.require_finalizable("s-000000")

    def test_minimal_profile_allows_local_retries_under_one_decision(self) -> None:
        self.service.record_edit_decision(
            {
                "target": "the sole box body",
                "operation": "translate",
                "parameters": ["choose a supported axis"],
                "placement": None,
                "orientation": None,
                "extent": "whole body",
                "feature_count": None,
                "preservation": ["preserve shape and topology"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
        )
        first = self.service._try_action("translate", vector=(1, 0, 0))
        second = self.service._try_action("translate", vector=(0, 1, 0))
        third = self.service._try_action("translate", vector=(0, 0, 1))

        self.assertEqual(
            [first.status, second.status, third.status],
            ["validated", "validated", "validated"],
        )

    def test_partial_candidate_promotion_is_durable_and_fail_closed(self) -> None:
        self.service.record_edit_decision(
            {
                "target": "the sole box body",
                "operation": "translate",
                "parameters": ["vector=(1,0,0)"],
                "placement": "one unit along +X",
                "orientation": None,
                "extent": "whole body",
                "feature_count": None,
                "preservation": ["preserve shape and topology"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
        )
        trial = self.service._try_action("translate", vector_mm=(1, 0, 0))

        with patch.object(
            self.service.operation_receipts,
            "bind_candidate",
            side_effect=OSError("simulated receipt failure"),
        ):
            with self.assertRaises(WorkbenchFailure) as caught:
                self.service.keep_trial(trial.trial_id)

        self.assertEqual(caught.exception.code, "promotion_transaction_failed")
        transaction = json.loads(
            (
                self.controller.store.root
                / "transactions/promotion-t-000000.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(transaction["state"], "FAILED")
        self.assertEqual(transaction["snapshot_id"], "s-000001")
        with self.assertRaises(WorkbenchFailure) as finalization:
            self.service.require_finalizable("s-000001")
        self.assertEqual(
            finalization.exception.code, "promotion_transaction_failed"
        )

    def test_review_is_harness_bound_to_exact_decision_candidate_and_packet(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        transport = _Transport([_response("critic-1", _review())])

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["candidate_snapshot_id"], snapshot_id)
        self.assertEqual(artifact["decision_revision_id"], revision_id)
        self.assertEqual(artifact["evidence_binding"]["candidate_snapshot_id"], snapshot_id)
        self.assertTrue(artifact["evidence_binding"]["packet_evidence_id"].startswith("cp-"))
        self.assertEqual(len(artifact["evidence_binding"]["atlas_evidence_ids"]), 2)
        self.assertNotIn("evidence_ids", artifact["model_review"])
        packet = json.loads(transport.requests[0]["input"][0]["content"][0]["text"])
        self.assertEqual(
            packet["start_context"],
            self.service.shared_start_context().to_agent_data(),
        )
        self.assertEqual(
            packet["operation_receipt"]["candidate_snapshot_id"],
            snapshot_id,
        )
        self.assertEqual(
            packet["operation_receipt"]["requested_physical_parameters"],
            {"vector_mm": [1.0, 0.0, 0.0]},
        )
        self.assertEqual(
            {tool["name"] for tool in transport.requests[0]["tools"]},
            {
                "critic_render",
                "critic_render_atlas",
                "critic_read_evidence",
                "critic_python_exec",
                "critic_python_eval",
            },
        )

    def test_python_kernel_has_exact_start_and_candidate_bindings(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        transport = _Transport(
            [
                _tool_response(
                    "critic-tool",
                    "call-python",
                    "critic_python_eval",
                    {"expression": "(start.val().Volume(), candidate.val().Volume())"},
                ),
                _response("critic-review", _review()),
            ]
        )

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        tool_output = json.loads(transport.requests[1]["input"][0]["output"])
        self.assertAlmostEqual(tool_output["result"]["value"][0], 24.0)
        self.assertAlmostEqual(tool_output["result"]["value"][1], 24.0)
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(len(artifact["evidence_binding"]["analysis_evidence"]), 1)
        binding = artifact["evidence_binding"]["analysis_evidence"][0]
        self.assertEqual(binding["critic_role"], "candidate_critic")
        self.assertEqual(
            binding["model_bindings"],
            {"CANDIDATE": snapshot_id, "START": "s-000000"},
        )
        self.assertTrue(Path(binding["artifact_path"]).is_file())

    def test_second_python_timeout_forces_review_without_python_tools(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        transport = _Transport(
            [
                _tool_response(
                    "critic-timeout-1",
                    "call-timeout-1",
                    "critic_python_eval",
                    {"expression": "candidate.val().Volume()"},
                ),
                _tool_response(
                    "critic-timeout-2",
                    "call-timeout-2",
                    "critic_python_eval",
                    {"expression": "start.val().Volume()"},
                ),
                _response("critic-review", _review()),
            ]
        )

        class TimeoutWorker:
            def __init__(self, **_kwargs):
                self.kernel_id = "timeout-kernel"

            def start(self):
                return self

            def execute(self, _command, _source):
                raise WorkbenchFailure(
                    "analysis_worker_timeout", "cell exceeded deadline"
                )

            def shutdown(self):
                return None

        with patch(
            "src.cad_workbench.critic_tools.PersistentAnalysisWorker",
            TimeoutWorker,
        ):
            result = MinimalCandidateCriticSession(
                self.service, self.config, self.ledger, transport
            ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        first_error = json.loads(transport.requests[1]["input"][0]["output"])
        second_error = json.loads(transport.requests[2]["input"][0]["output"])
        self.assertFalse(first_error["result"]["analysis_tools_disabled"])
        self.assertTrue(second_error["result"]["analysis_tools_disabled"])
        self.assertTrue(
            {
                "critic_python_exec",
                "critic_python_eval",
            }.isdisjoint(
                {tool["name"] for tool in transport.requests[2]["tools"]}
            )
        )

    def test_budget_governed_review_can_exceed_legacy_call_limit_and_logs_each_call(
        self,
    ) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        calls = [
            _tool_response(
                f"critic-tool-{index}",
                f"call-{index}",
                "critic_python_eval",
                {"expression": "candidate.val().Volume()"},
            )
            for index in range(13)
        ]
        transport = _Transport([*calls, _response("critic-review", _review())])

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.tool_call_count, 13)
        events = [
            json.loads(line)
            for line in self.ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        executions = [
            event
            for event in events
            if event.get("kind") == "minimal_candidate_critic_tool_execution"
        ]
        self.assertEqual(
            [event["call_id"] for event in executions],
            [f"call-{i}" for i in range(13)],
        )
        self.assertEqual(
            {event["name"] for event in executions}, {"critic_python_eval"}
        )
        self.assertTrue(
            all(
                event["arguments"] == {"expression": "candidate.val().Volume()"}
                for event in executions
            )
        )
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        evidence = artifact["evidence_binding"]["analysis_evidence"]
        self.assertEqual(len(evidence), 13)
        self.assertEqual(len({item["kernel_id"] for item in evidence}), 1)

    def test_invalid_contract_gets_one_correction_then_becomes_unavailable(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        invalid = {"verdict": "FINALIZE"}
        transport = _Transport(
            [_response("critic-1", invalid), _response("critic-2", invalid)]
        )

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(result.correction_count, 1)
        self.assertEqual(len(transport.requests), 2)

    def test_submission_cannot_finalize_an_unavailable_candidate_critic(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        invalid = {"verdict": "FINALIZE"}
        result = MinimalCandidateCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("critic-1", invalid), _response("critic-2", invalid)]),
        ).run(snapshot_id, revision_id)
        review = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        self.service.run_mode = "submission"

        with self.assertRaises(WorkbenchFailure) as caught:
            self.service.require_finalizable(snapshot_id, critic_review=review)

        self.assertEqual(caught.exception.code, "critic_review_unavailable")

    def test_incomplete_response_is_billed_without_correction(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        incomplete = SimpleNamespace(
            id="candidate-incomplete",
            status="incomplete",
            output=[],
            output_text="",
            usage=SimpleNamespace(
                input_tokens=123,
                output_tokens=45,
                input_tokens_details=SimpleNamespace(cached_tokens=7),
            ),
        )
        first_transport = _Transport([incomplete])
        first = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, first_transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(first.status, "UNAVAILABLE")
        self.assertEqual(first.usage, UsageTotals(123, 7, 45))
        self.assertEqual(first.correction_count, 0)

    def test_refusal_is_unavailable_without_contract_correction(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        refused = SimpleNamespace(
            id="candidate-refused",
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="refusal", refusal="cannot")],
                )
            ],
            output_text="",
            usage=SimpleNamespace(
                input_tokens=20,
                output_tokens=3,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )
        second_transport = _Transport([refused])
        second = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, second_transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(second.status, "UNAVAILABLE")
        self.assertEqual(second.correction_count, 0)
        self.assertEqual(len(second_transport.requests), 1)

    def test_concrete_defect_is_classified_for_one_solver_repair(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        issue = {
            "issue_id": "issue-1",
            "category": "PLACEMENT",
            "severity": "BLOCKING",
            "message": "The body moved along the wrong axis.",
            "suggested_change": "Translate along the requested axis.",
        }
        transport = _Transport([_response("critic-1", _review("REVISE", issues=[issue]))])

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "REVISION_REQUIRED")
        self.assertEqual(result.model_review["issues"][0]["category"], "PLACEMENT")

    def test_critic_cannot_contradict_harness_verified_physical_conversion(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        issue = {
            "issue_id": "issue-false-unit-conversion",
            "category": "EXPLICIT_DIMENSION",
            "severity": "BLOCKING",
            "message": "The converted kernel value uses the wrong physical unit.",
            "suggested_change": "Change the typed-action distance.",
        }
        false_review = _review("REVISE", issues=[issue])
        false_review["operation_receipt_conversion"] = "INCONSISTENT"
        false_review["checks"]["explicit_dimensions"] = "FAIL"
        transport = _Transport(
            [
                _response("critic-false-units", false_review),
                _response("critic-corrected", _review()),
            ]
        )

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.correction_count, 1)
        correction = json.loads(
            transport.requests[1]["input"][0]["content"][0]["text"]
        )
        self.assertIn("harness-verified", correction["error"])

    def test_finalize_requires_pass_for_each_applicable_check(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        invalid = _review()
        invalid["checks"]["preservation"] = "NOT_APPLICABLE"
        transport = _Transport(
            [
                _response("critic-missing-preservation", invalid),
                _response("critic-corrected-preservation", _review()),
            ]
        )

        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.correction_count, 1)
        correction = json.loads(
            transport.requests[1]["input"][0]["content"][0]["text"]
        )
        self.assertIn("preservation", correction["error"])

    def test_explicit_dimension_and_preservation_failures_cannot_finalize(self) -> None:
        snapshot_id, revision_id = self._register_and_keep(
            physical_receipt=False
        )
        for category, check_name in (
            ("EXPLICIT_DIMENSION", "explicit_dimensions"),
            ("PRESERVATION", "preservation"),
        ):
            with self.subTest(category=category):
                issue = {
                    "issue_id": f"issue-{category.lower()}",
                    "category": category,
                    "severity": "BLOCKING",
                    "message": "A hard request requirement failed.",
                    "suggested_change": "Repair and measure the exact candidate.",
                }
                payload = _review("REVISE", issues=[issue])
                payload["operation_receipt_conversion"] = "NOT_APPLICABLE"
                payload["checks"][check_name] = "FAIL"
                result = MinimalCandidateCriticSession(
                    self.service,
                    self.config,
                    self.ledger,
                    _Transport([_response(f"critic-{category}", payload)]),
                ).run(snapshot_id, revision_id)

                self.assertEqual(result.status, "REVISION_REQUIRED")
                self.assertEqual(result.model_review["checks"][check_name], "FAIL")

    def test_receipt_does_not_override_a_measured_geometry_dimension_failure(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        issue = {
            "issue_id": "issue-measured-dimension",
            "category": "EXPLICIT_DIMENSION",
            "severity": "BLOCKING",
            "message": "The exact candidate geometry does not measure as requested.",
            "suggested_change": "Repair the geometry while retaining the physical input.",
        }
        payload = _review("REVISE", issues=[issue])
        payload["checks"]["explicit_dimensions"] = "FAIL"

        result = MinimalCandidateCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("critic-measured-failure", payload)]),
        ).run(snapshot_id, revision_id)

        self.assertEqual(result.status, "REVISION_REQUIRED")
        self.assertEqual(
            result.model_review["operation_receipt_conversion"], "CONSISTENT"
        )

    def test_old_review_cannot_authorize_a_repaired_candidate(self) -> None:
        first_snapshot, first_revision = self._register_and_keep()
        first_result = MinimalCandidateCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("critic-first", _review())]),
        ).run(first_snapshot, first_revision)
        old_review = self.service.read_evidence(first_result.evidence_id)
        repair = self.service._try_action("noop_probe")
        repaired = self.service.keep_trial(repair.trial_id)

        with self.assertRaisesRegex(WorkbenchFailure, "critic_snapshot_mismatch"):
            self.service.require_finalizable(
                repaired.snapshot_id, critic_review=old_review
            )

    def test_second_concrete_failure_is_terminal_and_third_attempt_is_blocked(self) -> None:
        self._register_and_keep()
        repair = self.service._try_action("noop_probe")
        repaired = self.service.keep_trial(repair.trial_id)
        revision_id = self.service.edit_decisions.current_revision_id()
        issue = {
            "issue_id": "issue-hard",
            "category": "PRESERVATION",
            "severity": "BLOCKING",
            "message": "Unrelated geometry changed after repair.",
            "suggested_change": "No further repair is allowed in this run.",
        }
        payload = _review(
            "REVISE", issues=[issue], receipt_conversion="NOT_APPLICABLE"
        )
        payload["checks"]["preservation"] = "FAIL"
        result = MinimalCandidateCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("critic-repair", payload)]),
        ).run(repaired.snapshot_id, revision_id)

        with self.assertRaisesRegex(
            WorkbenchFailure, "critic_confirmed_candidate_defect"
        ):
            self.service.require_finalizable(
                repaired.snapshot_id,
                critic_review=self.service.read_evidence(result.evidence_id),
            )
        third = self.service._try_action("noop_probe")
        with self.assertRaisesRegex(WorkbenchFailure, "candidate_repair_limit"):
            self.service.keep_trial(third.trial_id)

    def test_candidate_review_respects_aggregate_cost_ceiling_before_api_call(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        transport = _Transport([])

        with self.assertRaisesRegex(
            WorkbenchFailure, "estimated_cost_budget_exhausted"
        ):
            MinimalCandidateCriticSession(
                self.service,
                replace(self.config, max_estimated_cost_usd=0.001),
                self.ledger,
                transport,
                initial_usage=UsageTotals(output_tokens=1000),
            ).run(snapshot_id, revision_id)

        self.assertEqual(transport.requests, [])

    def test_tampered_bound_operation_receipt_cannot_finalize(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        result = MinimalCandidateCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("critic-1", _review())]),
        ).run(snapshot_id, revision_id)
        review = self.service.read_evidence(result.evidence_id)
        receipt_path = (
            self.controller.store.root
            / "snapshots"
            / snapshot_id
            / "operation_receipt.json"
        )
        receipt_path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.service.require_finalizable(snapshot_id, critic_review=review)

    def test_tampered_bound_python_cell_cannot_finalize(self) -> None:
        snapshot_id, revision_id = self._register_and_keep()
        transport = _Transport(
            [
                _tool_response(
                    "critic-tool",
                    "call-python",
                    "critic_python_eval",
                    {"expression": "candidate.val().Volume()"},
                ),
                _response("critic-review", _review()),
            ]
        )
        result = MinimalCandidateCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(snapshot_id, revision_id)
        review = self.service.read_evidence(result.evidence_id)
        cell_path = Path(
            review["evidence_binding"]["analysis_evidence"][0]["artifact_path"]
        )
        cell_path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.service.require_finalizable(snapshot_id, critic_review=review)


if __name__ == "__main__":
    unittest.main()
