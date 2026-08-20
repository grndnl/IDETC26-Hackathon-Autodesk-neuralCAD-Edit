from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.interpretation import (
    parse_scout_response,
    validate_scout_report,
)
from src.cad_workbench.interpretation_session import ScoutSession, build_scout_input
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig, UsageTotals
from src.cad_workbench.run_ledger import RunLedger


def scout_report(*, material: bool = True) -> dict[str, object]:
    report: dict[str, object] = {
        "ambiguity": {
            "material": material,
            "dimensions": ["referent", "surface", "axis"] if material else [],
            "rationale": "The request may refer to different object regions.",
        },
        "referent_hypotheses": [
            {
                "id": "ref-001",
                "request_phrase": "larger feature",
                "object_or_component_description": "rounded body",
                "candidate_regions": ["rounded end region"],
                "evidence": ["request-text"],
                "counterevidence": [],
                "uncertainties": ["feature boundary is not explicit"],
            },
            {
                "id": "ref-002",
                "request_phrase": "larger feature",
                "object_or_component_description": "long wall region",
                "candidate_regions": ["long exterior wall"],
                "evidence": ["request-text"],
                "counterevidence": [],
                "uncertainties": ["face prominence may not imply component size"],
            },
        ],
        "geometric_hypotheses": [
            {
                "id": "geo-001",
                "referent_id": "ref-001",
                "candidate_region": "rounded end wall",
                "target_handles": [],
                "axis_or_direction": "longitudinal axis",
                "literal_relationships": ["axis parallel to target surface"],
                "predicted_geometry": "annulus attached at the rounded end",
                "semantic_signature": {
                    "referent_id": "ref-001",
                    "target_kind": "rounded_end_wall",
                    "axis_family": "longitudinal",
                    "operation_family": "additive_eyelet",
                    "count": 1,
                    "spatial_relation": "tangent",
                    "behavior_class": "end_attachment",
                },
                "evidence": [],
                "counterevidence": [],
            },
            {
                "id": "geo-002",
                "referent_id": "ref-002",
                "candidate_region": "long planar wall",
                "target_handles": [],
                "axis_or_direction": "transverse axis",
                "literal_relationships": ["axis parallel to target surface"],
                "predicted_geometry": "annulus attached to the long wall",
                "semantic_signature": {
                    "referent_id": "ref-002",
                    "target_kind": "long_wall",
                    "axis_family": "transverse",
                    "operation_family": "additive_eyelet",
                    "count": 1,
                    "spatial_relation": "tangent",
                    "behavior_class": "side_attachment",
                },
                "evidence": [],
                "counterevidence": [],
            },
        ],
        "intent_model": {
            "intended_outcome": "Create a usable attachment while preserving the object.",
            "claims": [
                {
                    "id": "intent-001",
                    "statement": "The attachment opening must remain usable.",
                    "strength": "STRONGLY_IMPLIED",
                    "blocking": True,
                    "evidence": ["request-text"],
                },
                {
                    "id": "intent-002",
                    "statement": "A balanced hanging orientation may be preferable.",
                    "strength": "SPECULATIVE",
                    "blocking": False,
                    "evidence": [],
                },
            ],
            "must_be_true": ["the attachment is connected"],
            "must_not_happen": ["the requested opening is blocked"],
            "whole_object_considerations": ["existing function remains available"],
            "uncertainties": ["preferred hanging orientation is not explicit"],
        },
        "behavioral_predictions": [
            {
                "hypothesis_id": "geo-001",
                "prediction": "The object is supported near an end.",
                "failure_modes": ["attachment is disconnected"],
                "evidence_needed": ["connection and clearance evidence"],
            },
            {
                "hypothesis_id": "geo-002",
                "prediction": "The object is supported from its side.",
                "failure_modes": ["existing opening is obstructed"],
                "evidence_needed": ["opening clearance evidence"],
            },
        ],
        "discriminating_evidence_needed": [
            {
                "hypothesis_ids": ["geo-001", "geo-002"],
                "question": "Which region is the requested larger component?",
                "suggested_observations": ["component-level views and bounds"],
            }
        ],
        "material_questions": [
            {
                "dimension": "TARGET_COMPONENT",
                "intent_strength": "EXPLICIT",
                "decision_materiality": "GEOMETRY_CHANGING",
                "statement": "Which component does the request identify?",
                "blocking": True,
                "related_hypothesis_ids": ["geo-001", "geo-002"],
                "alternatives": [
                    {
                        "description": "rounded body component",
                        "geometric_state": "target region is the rounded end wall",
                    },
                    {
                        "description": "long wall component",
                        "geometric_state": "target region is the long planar wall",
                    },
                ],
            },
            {
                "dimension": "ORIENTATION",
                "intent_strength": "STRONGLY_IMPLIED",
                "decision_materiality": "GEOMETRY_CHANGING",
                "statement": "Which axis family should orient the new feature?",
                "blocking": True,
                "related_hypothesis_ids": ["geo-001", "geo-002"],
                "alternatives": [
                    {
                        "description": "longitudinal axis",
                        "geometric_state": "axis follows the object length",
                    },
                    {
                        "description": "transverse axis",
                        "geometric_state": "axis crosses the object width",
                    },
                ],
            },
        ],
    }
    if not material:
        report["referent_hypotheses"] = report["referent_hypotheses"][:1]
        report["geometric_hypotheses"] = report["geometric_hypotheses"][:1]
        report["behavioral_predictions"] = report["behavioral_predictions"][:1]
        report["discriminating_evidence_needed"] = []
        report["material_questions"] = []
    return report


def response_for(report: object) -> object:
    return SimpleNamespace(
        output_text=json.dumps(report),
        output=[],
    )


def api_response(response_id: str, output: list[object]) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=output,
        output_text=(
            output[0].content[0].text
            if output and getattr(output[0], "type", None) == "message"
            else ""
        ),
        usage=SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=20),
            output_tokens=50,
        ),
    )


def report_response() -> object:
    return api_response(
        "scout-r2",
        [
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text", text=json.dumps(scout_report())
                    )
                ],
            )
        ],
    )


class ScriptedTransport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        return next(self.responses)


class InterpretationContractTests(unittest.TestCase):
    def test_unambiguous_report_accepts_one_interpretation(self) -> None:
        validated = validate_scout_report(scout_report(material=False))

        self.assertFalse(validated["ambiguity"]["material"])
        self.assertEqual(len(validated["geometric_hypotheses"]), 1)

    def test_material_report_accepts_distinct_semantic_signatures(self) -> None:
        validated = validate_scout_report(scout_report())

        self.assertTrue(validated["ambiguity"]["material"])
        self.assertEqual(len(validated["geometric_hypotheses"]), 2)

    def test_material_report_rejects_coordinate_only_duplicates(self) -> None:
        report = scout_report()
        report["geometric_hypotheses"][1]["semantic_signature"] = copy.deepcopy(
            report["geometric_hypotheses"][0]["semantic_signature"]
        )

        with self.assertRaisesRegex(WorkbenchFailure, "scout_invalid_response"):
            validate_scout_report(report)

    def test_speculative_claim_keeps_blocking_value_while_materiality_controls_question(self) -> None:
        report = scout_report()
        report["intent_model"]["claims"][1]["blocking"] = True
        question = report["material_questions"][1]
        question["dimension"] = "OTHER"
        question["intent_strength"] = "SPECULATIVE"
        question["decision_materiality"] = "LOW_IMPACT"
        question["blocking"] = True

        validated = validate_scout_report(report)

        self.assertTrue(validated["intent_model"]["claims"][1]["blocking"])
        self.assertFalse(validated["material_questions"][1]["blocking"])
        self.assertTrue(report["intent_model"]["claims"][1]["blocking"])
        self.assertTrue(report["material_questions"][1]["blocking"])

    def test_speculative_geometry_changing_question_is_normalized_to_blocking(self) -> None:
        report = scout_report()
        question = report["material_questions"][1]
        question["intent_strength"] = "SPECULATIVE"
        question["decision_materiality"] = "GEOMETRY_CHANGING"
        question["blocking"] = False

        validated = validate_scout_report(report)

        normalized = validated["material_questions"][1]
        self.assertEqual(normalized["intent_strength"], "SPECULATIVE")
        self.assertEqual(normalized["decision_materiality"], "GEOMETRY_CHANGING")
        self.assertTrue(normalized["blocking"])

    def test_geometric_decision_dimension_rejects_low_materiality(self) -> None:
        report = scout_report()
        question = report["material_questions"][1]
        question["decision_materiality"] = "LOW_IMPACT"

        with self.assertRaisesRegex(
            WorkbenchFailure, "geometry-changing decision"
        ):
            validate_scout_report(report)

    def test_orientation_question_rejects_alternatives_that_change_fixed_context(self) -> None:
        report = scout_report()
        orientation = report["material_questions"][1]
        orientation["alternatives"][0]["geometric_state"] = {
            "dimension_value": "longitudinal",
            "fixed_context": "rounded end wall on the larger component",
        }
        orientation["alternatives"][1]["geometric_state"] = {
            "dimension_value": "transverse",
            "fixed_context": "long planar wall on the larger component",
        }

        with self.assertRaisesRegex(
            WorkbenchFailure, "share one fixed context"
        ):
            validate_scout_report(report)

    def test_orientation_question_accepts_generic_controlled_alternatives(self) -> None:
        report = scout_report()
        orientation = report["material_questions"][1]
        orientation["alternatives"][0]["geometric_state"] = {
            "dimension_value": "longitudinal",
            "fixed_context": "rounded end wall on the larger component",
        }
        orientation["alternatives"][1]["geometric_state"] = {
            "dimension_value": "transverse",
            "fixed_context": "rounded end wall on the larger component",
        }

        validated = validate_scout_report(report)

        self.assertEqual(
            [
                item["geometric_state"]["dimension_value"]
                for item in validated["material_questions"][1]["alternatives"]
            ],
            ["longitudinal", "transverse"],
        )

    def test_orientation_question_accepts_controlled_axis_hypotheses(self) -> None:
        report = scout_report()
        transverse = copy.deepcopy(report["geometric_hypotheses"][0])
        transverse["id"] = "geo-003"
        transverse["axis_or_direction"] = "transverse axis"
        transverse["semantic_signature"]["axis_family"] = "transverse"
        report["geometric_hypotheses"].append(transverse)
        report["behavioral_predictions"].append(
            {
                "hypothesis_id": "geo-003",
                "prediction": "The same end attachment uses the transverse axis.",
                "failure_modes": ["hanging direction is awkward"],
                "evidence_needed": ["matched end-view comparison"],
            }
        )
        orientation = report["material_questions"][1]
        orientation["related_hypothesis_ids"] = ["geo-001", "geo-003"]
        orientation["alternatives"][0]["geometric_state"] = {
            "dimension_value": "longitudinal",
            "fixed_context": "rounded end wall on the larger component",
        }
        orientation["alternatives"][1]["geometric_state"] = {
            "dimension_value": "transverse",
            "fixed_context": "rounded end wall on the larger component",
        }

        validated = validate_scout_report(report)

        self.assertEqual(
            validated["material_questions"][1]["related_hypothesis_ids"],
            ["geo-001", "geo-003"],
        )

    def test_parser_rejects_malformed_and_incomplete_output(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "scout_invalid_response"):
            parse_scout_response(response_for({"ambiguity": {}}))
        with self.assertRaisesRegex(WorkbenchFailure, "scout_invalid_response"):
            parse_scout_response(SimpleNamespace(output_text="not-json", output=[]))

    def test_model_cannot_emit_harness_only_unknown_question(self) -> None:
        report = scout_report()
        report["material_questions"][0]["dimension"] = "UNKNOWN"
        report["material_questions"][0]["alternatives"] = []

        with self.assertRaisesRegex(WorkbenchFailure, "scout_invalid_response"):
            validate_scout_report(report)

    def test_parser_returns_detached_validated_report(self) -> None:
        report = scout_report()

        parsed = parse_scout_response(response_for(report))
        report["ambiguity"]["rationale"] = "mutated"

        self.assertNotEqual(parsed["ambiguity"]["rationale"], "mutated")


class ScoutSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        step = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
        task = TaskSpec(
            "scout-session", "Attach a feature to the larger region.", "edit", "box", step
        )
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.config = OpenAIOrchestratorConfig.live_one_case()
        self.ledger = RunLedger.initialize(
            self.controller.store.root, task_id=task.task_id, config=self.config
        )

    def test_build_scout_input_creates_render_directory(self) -> None:
        scout_root = self.controller.store.root / "interpretation" / "input-test"
        scout_root.mkdir(parents=True)

        messages, evidence = build_scout_input(
            self.service, scout_root=scout_root, views=("front",)
        )

        self.assertEqual(evidence["views"], ["front"])
        self.assertEqual(
            evidence["available_start_evidence_ids"]["xcaf_metadata"],
            "xcaf-start",
        )
        self.assertTrue((scout_root / "start" / "tmp_front.png").is_file())
        self.assertEqual(len(messages), 1)

    @patch(
        "src.cad_workbench.interpretation_session.build_scout_input",
        return_value=([{"role": "user", "content": []}], {"views": []}),
    )
    def test_session_is_fresh_read_only_and_registers_immutable_artifact(
        self, _input
    ) -> None:
        tool_call = api_response(
            "scout-r1",
            [
                SimpleNamespace(
                    type="function_call",
                    call_id="scout-call-1",
                    name="critic_list_entities",
                    arguments=json.dumps(
                        {"role": "START", "kind": "face", "offset": 0, "limit": 5}
                    ),
                )
            ],
        )
        transport = ScriptedTransport([tool_call, report_response()])
        before_snapshots = tuple(self.controller.snapshots)
        session = ScoutSession(
            self.service,
            self.config,
            self.ledger,
            transport,
            initial_usage=UsageTotals(input_tokens=10, output_tokens=5),
        )

        result = session.run()

        self.assertEqual(result.evidence_id, "sc-000000")
        self.assertEqual(result.response_ids, ("scout-r1", "scout-r2"))
        self.assertEqual(result.tool_call_count, 1)
        self.assertEqual(result.usage.input_tokens, 200)
        self.assertEqual(tuple(self.controller.snapshots), before_snapshots)
        self.assertEqual(self.controller.trials, ())
        first, second = transport.requests
        self.assertNotIn("previous_response_id", first)
        self.assertEqual(second["previous_response_id"], "scout-r1")
        self.assertEqual(
            [request["max_output_tokens"] for request in transport.requests],
            [16384, 16384],
        )
        solver_tools = {
            "python_exec",
            "python_eval",
            "workbench_status",
            "finish_snapshot",
        }
        for request in transport.requests:
            self.assertTrue(
                {tool["name"] for tool in request["tools"]}.isdisjoint(solver_tools)
            )
        registered = self.service.read_evidence("sc-000000")
        self.assertEqual(registered["report"], result.report)
        self.assertEqual(
            self.service.latest_scout_evidence()["evidence_id"], "sc-000000"
        )
        question_state = self.controller.questions.current_state()
        self.assertEqual(question_state["revision_id"], "qrev-000000")
        self.assertEqual(
            [item["dimension"] for item in question_state["questions"]],
            ["TARGET_COMPONENT", "ORIENTATION"],
        )
        self.assertEqual(len(self.controller.questions.open_blocking_questions()), 2)
        shadow = self.service.shadow_contract_projection()
        self.assertTrue(shadow["authoritative"])
        self.assertEqual(shadow["authority"], "decision-obligations-v1")
        self.assertIn(
            "TARGET_COMPONENT",
            {item["dimension"] for item in shadow["active_clauses"]},
        )
        self.assertIn(
            "ORIENTATION",
            {item["dimension"] for item in shadow["active_clauses"]},
        )
        self.assertTrue(
            (
                self.controller.store.root
                / "request/contract/shadow/revisions/rc-000001.json"
            ).is_file()
        )
        self.assertTrue(
            (
                self.controller.store.root / "request/contract/shadow/metrics.jsonl"
            ).is_file()
        )
        result.artifact_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(WorkbenchFailure, "evidence_integrity_error"):
            self.service.read_evidence("sc-000000")

    @patch(
        "src.cad_workbench.interpretation_session.build_scout_input",
        return_value=([{"role": "user", "content": []}], {"views": []}),
    )
    def test_invalid_report_gets_in_session_contract_correction(self, _input) -> None:
        invalid = scout_report()
        invalid["geometric_hypotheses"][1]["semantic_signature"] = copy.deepcopy(
            invalid["geometric_hypotheses"][0]["semantic_signature"]
        )
        transport = ScriptedTransport(
            [
                api_response(
                    "scout-invalid",
                    [
                        SimpleNamespace(
                            type="message",
                            content=[
                                SimpleNamespace(
                                    type="output_text", text=json.dumps(invalid)
                                )
                            ],
                        )
                    ],
                ),
                report_response(),
            ]
        )

        result = ScoutSession(
            self.service,
            self.config,
            self.ledger,
            transport,
            initial_usage=UsageTotals(),
        ).run()

        self.assertEqual(result.response_ids, ("scout-invalid", "scout-r2"))
        self.assertEqual(result.usage.input_tokens, 200)
        self.assertEqual(transport.requests[1]["previous_response_id"], "scout-invalid")
        correction = json.loads(
            transport.requests[1]["input"][0]["content"][0]["text"]
        )
        self.assertEqual(correction["observation_type"], "scout_contract_correction")
        kinds = [
            json.loads(line)["kind"]
            for line in self.ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("scout_response_rejected", kinds)

    @patch(
        "src.cad_workbench.interpretation_session.build_scout_input",
        return_value=([{"role": "user", "content": []}], {"views": []}),
    )
    def test_invalid_reports_degrade_to_registered_blocking_unknown(self, _input) -> None:
        invalid_responses = []
        for index in range(4):
            invalid_responses.append(
                api_response(
                    f"scout-invalid-{index}",
                    [
                        SimpleNamespace(
                            type="message",
                            content=[
                                SimpleNamespace(
                                    type="output_text",
                                    text=json.dumps({"ambiguity": {}}),
                                )
                            ],
                        )
                    ],
                )
            )
        transport = ScriptedTransport(invalid_responses)

        result = ScoutSession(
            self.service,
            self.config,
            self.ledger,
            transport,
            initial_usage=UsageTotals(),
        ).run()

        self.assertEqual(len(transport.requests), 4)
        self.assertEqual(len(result.response_ids), 4)
        self.assertEqual(result.usage.input_tokens, 400)
        corrections = [
            json.loads(request["input"][0]["content"][0]["text"])
            for request in transport.requests[1:]
        ]
        self.assertTrue(
            all(
                item["observation_type"] == "scout_contract_correction"
                for item in corrections
            )
        )
        artifact = self.service.read_evidence(result.evidence_id)
        self.assertTrue(artifact["fallback"])
        self.assertEqual(artifact["correction_attempt_count"], 3)
        self.assertEqual(len(artifact["parse_diagnostics"]), 4)
        self.assertEqual(
            artifact["request_text"],
            "Attach a feature to the larger region.",
        )
        question = result.report["material_questions"][0]
        self.assertEqual(question["dimension"], "UNKNOWN")
        self.assertEqual(question["alternatives"], [])
        open_questions = self.controller.questions.open_blocking_questions()
        self.assertEqual(len(open_questions), 1)
        self.assertEqual(open_questions[0]["dimension"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
