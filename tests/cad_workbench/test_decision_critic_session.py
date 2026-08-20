from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.decision_critic_session import DecisionCriticSession
from src.cad_workbench.edit_decision import DecisionAlternative, MaterialChoice
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig, UsageTotals
from src.cad_workbench.run_ledger import RunLedger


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


def _response(response_id: str, payload: dict[str, object]) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=json.dumps(payload),
        output=[],
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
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
            input_tokens=10,
            output_tokens=5,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _review(
    verdict: str = "ACCEPT",
    *,
    issues: list[dict[str, object]] | None = None,
    omitted_dimensions: list[str] | None = None,
) -> dict[str, object]:
    return {
        "verdict": verdict,
        "summary": "The selected interpretation is supported.",
        "issues": [] if issues is None else issues,
        "omitted_dimensions": (
            [] if omitted_dimensions is None else omitted_dimensions
        ),
    }


class DecisionCriticSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec(
            "decision-task",
            "Place the button approximately near the upper right corner.",
            "edit",
            "box",
            start,
        )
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
        )
        self.config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root,
            task_id=task.task_id,
            config=self.config,
        )
        registered = self.service.record_edit_decision(
            {
                "target": "button on the front face",
                "operation": "place",
                "parameters": [],
                "placement": "upper right quadrant with an even border",
                "orientation": None,
                "extent": None,
                "feature_count": 1,
                "preservation": ["preserve unrelated geometry"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": ["No exact offset was supplied."],
            }
        )
        self.revision_id = registered["revision_id"]

    def tearDown(self) -> None:
        self.service.close()
        self.temp_dir.cleanup()

    def test_fresh_review_uses_read_only_start_bound_tools_and_writes_artifact(self) -> None:
        transport = _Transport([_response("resp-1", _review())])

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.review_id, "dc-000000")
        self.assertTrue(result.artifact_path.is_file())
        request = transport.requests[0]
        observation = json.loads(request["input"][0]["content"][0]["text"])
        self.assertEqual(
            observation["start_context"],
            self.service.shared_start_context().to_agent_data(),
        )
        self.assertEqual(observation["start_atlas"]["source_id"], "s-000000")
        self.assertEqual(
            observation["cited_evidence"],
            [
                {
                    "content": self.service.read_evidence("s-000000"),
                    "evidence_id": "s-000000",
                    "truncated": False,
                }
            ],
        )
        self.assertTrue(
            any(
                part.get("type") == "input_image"
                for part in request["input"][0]["content"]
            )
        )
        tool_names = {tool["name"] for tool in request["tools"]}
        self.assertEqual(
            tool_names,
            {
                "critic_render",
                "critic_render_atlas",
                "critic_read_evidence",
                "critic_python_exec",
                "critic_python_eval",
            },
        )
        for tool in request["tools"]:
            role = tool["parameters"]["properties"].get("role")
            if role is not None:
                self.assertEqual(role["enum"], ["START"])
        self.assertNotIn("previous_response_id", request)

    def test_python_kernel_is_start_only_and_bound_into_review_artifact(self) -> None:
        transport = _Transport(
            [
                _tool_response(
                    "resp-tool",
                    "call-python",
                    "critic_python_eval",
                    {"expression": "('candidate' in globals(), start.val().Volume())"},
                ),
                _response("resp-review", _review()),
            ]
        )

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        tool_output = json.loads(transport.requests[1]["input"][0]["output"])
        self.assertFalse(tool_output["result"]["value"][0])
        self.assertAlmostEqual(tool_output["result"]["value"][1], 24.0)
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(len(artifact["analysis_evidence"]), 1)
        binding = artifact["analysis_evidence"][0]
        self.assertEqual(binding["critic_role"], "decision_critic")
        self.assertEqual(binding["model_bindings"], {"START": "s-000000"})
        self.assertTrue(Path(binding["artifact_path"]).is_file())

    def test_budget_governed_review_can_exceed_legacy_call_limit_and_logs_each_call(
        self,
    ) -> None:
        calls = [
            _tool_response(
                f"resp-tool-{index}",
                f"call-{index}",
                "critic_python_eval",
                {"expression": "start.val().Volume()"},
            )
            for index in range(9)
        ]
        transport = _Transport([*calls, _response("resp-review", _review())])

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.tool_call_count, 9)
        events = [
            json.loads(line)
            for line in self.ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        executions = [
            event
            for event in events
            if event.get("kind") == "decision_critic_tool_execution"
        ]
        self.assertEqual(
            [event["call_id"] for event in executions],
            [f"call-{i}" for i in range(9)],
        )
        self.assertEqual(
            {event["name"] for event in executions}, {"critic_python_eval"}
        )
        self.assertTrue(
            all(
                event["arguments"] == {"expression": "start.val().Volume()"}
                for event in executions
            )
        )
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        evidence = artifact["analysis_evidence"]
        self.assertEqual(len(evidence), 9)
        self.assertEqual(len({item["kernel_id"] for item in evidence}), 1)

    def test_invalid_review_gets_exactly_one_contract_correction(self) -> None:
        invalid = _review(omitted_dimensions=["PLACEMENT"])
        transport = _Transport(
            [_response("resp-1", invalid), _response("resp-2", _review())]
        )

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.correction_count, 1)
        self.assertEqual(len(transport.requests), 2)
        self.assertEqual(transport.requests[1]["previous_response_id"], "resp-1")
        correction_text = transport.requests[1]["input"][0]["content"][0]["text"]
        self.assertIn("contract_correction", correction_text)

    def test_substantive_omission_feedback_is_returned_to_solver(self) -> None:
        issue = {
            "issue_id": "issue-1",
            "dimension": "PLACEMENT",
            "severity": "BLOCKING",
            "message": "The border offset is not justified by model evidence.",
            "suggested_change": "Inspect the face margins and choose a supported offset.",
        }
        transport = _Transport(
            [_response("resp-1", _review("REVISE", issues=[issue], omitted_dimensions=["PLACEMENT"]))]
        )

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        self.assertEqual(result.status, "REVISION_REQUIRED")
        self.assertEqual(result.review["issues"][0]["dimension"], "PLACEMENT")

    def test_revised_decision_binds_registered_review_as_parent_owned_provenance(self) -> None:
        issue = {
            "issue_id": "issue-placement",
            "dimension": "PLACEMENT",
            "severity": "BLOCKING",
            "message": "The border offset is not justified.",
            "suggested_change": "Use an offset supported by the measured face margins.",
        }
        review = DecisionCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("resp-revise", _review("REVISE", issues=[issue]))]),
        ).run(self.revision_id)

        revised = self.service.record_edit_decision(
            {
                "target": "button on the front face",
                "operation": "place",
                "parameters": ["equal 0.25 mm top and right margins"],
                "placement": "0.25 mm from the top and right borders",
                "orientation": None,
                "extent": None,
                "feature_count": 1,
                "preservation": ["preserve unrelated geometry"],
                "material_choices": [],
                "evidence_ids": ["s-000000", review.review_id],
                "limitations": [],
            }
        )

        self.assertEqual(revised["revision_id"], "d-000001")
        current = self.service.edit_decisions.read("d-000001")
        self.assertEqual(current.interpretation_review_id, "dc-000000")
        self.assertIn("dc-000000", current.evidence_ids)

    def test_rejected_decision_requires_fresh_review_even_when_revised_route_is_clear(
        self,
    ) -> None:
        root = Path(self.temp_dir.name) / "sticky-review"
        root.mkdir()
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("sticky-task", "Add a slot.", "edit", "box", start)
        controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        service = WorkbenchService(
            controller,
            run_mode="strict",
            architecture_profile="minimal_adaptive",
        )
        self.addCleanup(service.close)
        ledger = RunLedger.initialize(
            controller.store.root,
            task_id=task.task_id,
            config=self.config,
        )
        choice = MaterialChoice(
            choice_id="slot-orientation",
            dimension="ORIENTATION",
            materiality="GEOMETRY_CHANGING",
            confidence="SUPPORTED",
            fixed_context=(("target", "front face"),),
            alternatives=(
                DecisionAlternative("horizontal", "horizontal"),
                DecisionAlternative("vertical", "vertical"),
            ),
            selected_alternative_id="horizontal",
            rationale="The long face axis suggests a horizontal slot.",
        )
        first = service.record_edit_decision(
            {
                "target": "front face",
                "operation": "cut slot",
                "parameters": [],
                "placement": "centered",
                "orientation": "horizontal",
                "extent": None,
                "feature_count": 1,
                "preservation": ["preserve unrelated geometry"],
                "material_choices": [choice.to_data()],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
        )
        issue = {
            "issue_id": "issue-slot-orientation",
            "dimension": "ORIENTATION",
            "severity": "BLOCKING",
            "message": "The selected orientation is not supported.",
            "suggested_change": "Choose the orientation supported by the face.",
        }
        rejected = DecisionCriticSession(
            service,
            self.config,
            ledger,
            _Transport(
                [_response("reject-orientation", _review("REVISE", issues=[issue]))]
            ),
        ).run(first["revision_id"])
        revised = service.record_edit_decision(
            {
                "target": "front face",
                "operation": "cut slot",
                "parameters": [],
                "placement": "centered",
                "orientation": "vertical",
                "extent": None,
                "feature_count": 1,
                "preservation": ["preserve unrelated geometry"],
                "material_choices": [],
                "evidence_ids": ["s-000000", rejected.review_id],
                "limitations": [],
            }
        )
        self.assertFalse(revised["interpretation_challenge_required"])

        with self.assertRaisesRegex(WorkbenchFailure, "decision_review_required"):
            service._try_action("noop_probe")

        transport = _Transport([_response("accept-revision", _review())])
        accepted = DecisionCriticSession(
            service, self.config, ledger, transport
        ).run(revised["revision_id"])
        observation = json.loads(
            transport.requests[0]["input"][0]["content"][0]["text"]
        )

        self.assertEqual(accepted.status, "ACCEPTED")
        self.assertEqual(
            observation["parent_revision_review"]["review"]["issues"][0]["issue_id"],
            "issue-slot-orientation",
        )
        self.assertEqual(service._try_action("noop_probe").status, "validated")

    def test_review_outage_degrades_to_registered_unavailable_result(self) -> None:
        transport = _Transport([RuntimeError("service unavailable")])

        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)

        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertIsNone(result.review)
        self.assertTrue(result.artifact_path.is_file())
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["status"], "UNAVAILABLE")
        self.assertIn("RuntimeError", artifact["limitation"])

    def test_incomplete_response_is_billed_without_correction(self) -> None:
        incomplete = SimpleNamespace(
            id="resp-incomplete",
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
        first = DecisionCriticSession(
            self.service, self.config, self.ledger, first_transport
        ).run(self.revision_id)

        self.assertEqual(first.status, "UNAVAILABLE")
        self.assertEqual(first.usage, UsageTotals(123, 7, 45))
        self.assertEqual(first.correction_count, 0)

    def test_refusal_is_unavailable_without_contract_correction(self) -> None:
        refused = SimpleNamespace(
            id="resp-refused",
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
        second = DecisionCriticSession(
            self.service, self.config, self.ledger, second_transport
        ).run(self.revision_id)

        self.assertEqual(second.status, "UNAVAILABLE")
        self.assertEqual(second.correction_count, 0)
        self.assertEqual(len(second_transport.requests), 1)

    def test_unavailable_required_review_cannot_authorize_candidate_creation(self) -> None:
        result = DecisionCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([RuntimeError("service unavailable")]),
        ).run(self.revision_id)

        self.assertEqual(result.status, "UNAVAILABLE")
        with self.assertRaisesRegex(
            WorkbenchFailure, "decision_review_unavailable"
        ):
            self.service._try_action("noop_probe")

    def test_decision_review_respects_aggregate_cost_ceiling_before_api_call(self) -> None:
        transport = _Transport([])
        config = replace(self.config, max_estimated_cost_usd=0.001)

        with self.assertRaisesRegex(
            WorkbenchFailure, "estimated_cost_budget_exhausted"
        ):
            DecisionCriticSession(
                self.service,
                config,
                self.ledger,
                transport,
                initial_usage=UsageTotals(output_tokens=1000),
            ).run(self.revision_id)

        self.assertEqual(transport.requests, [])

    def test_tampered_decision_review_cannot_authorize_candidate_creation(self) -> None:
        result = DecisionCriticSession(
            self.service,
            self.config,
            self.ledger,
            _Transport([_response("resp-1", _review())]),
        ).run(self.revision_id)
        result.artifact_path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.service._try_action("noop_probe")

    def test_tampered_bound_python_cell_invalidates_decision_review(self) -> None:
        transport = _Transport(
            [
                _tool_response(
                    "resp-tool",
                    "call-python",
                    "critic_python_eval",
                    {"expression": "start.val().Volume()"},
                ),
                _response("resp-review", _review()),
            ]
        )
        result = DecisionCriticSession(
            self.service, self.config, self.ledger, transport
        ).run(self.revision_id)
        artifact = json.loads(result.artifact_path.read_text(encoding="utf-8"))
        cell_path = Path(artifact["analysis_evidence"][0]["artifact_path"])
        cell_path.write_text("{}\n", encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.service._try_action("noop_probe")


if __name__ == "__main__":
    unittest.main()
