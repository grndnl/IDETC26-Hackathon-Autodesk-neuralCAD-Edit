from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.budget import BudgetGuard
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.openai_orchestrator import OpenAIOrchestrator
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.runtime import WorkbenchRuntime
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.render_fakes import install_fast_rendering


def _usage(input_tokens=100, output_tokens=30):
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
    )


def _response(response_id: str, output):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=list(output),
        usage=_usage(),
        incomplete_details=None,
    )


def _call(response_id: str, call_id: str, name: str, arguments):
    return _response(
        response_id,
        [
            SimpleNamespace(
                type="function_call",
                id=f"item-{call_id}",
                call_id=call_id,
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
    )


def _review(response_id: str, payload):
    text = json.dumps(payload)
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=text,
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
        usage=_usage(),
        incomplete_details=None,
    )


class _Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create_response(self, **kwargs):
        self.requests.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected API request")
        return self.responses.pop(0)


class LateCommitmentOrchestratorTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        self.task = TaskSpec(
            "late-orchestrator-task",
            "Move one box 2 mm left and preserve its volume.",
            "edit",
            "box.step",
            start,
        )
        self.controller = WorkbenchController.start(
            self.task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.guard = BudgetGuard(
            max_trials=64, max_renders=256, max_wall_time_seconds=600
        )
        self.service = WorkbenchService(
            self.controller,
            viewport_size=(64, 64),
            budget_guard=self.guard,
            allow_worker_finish=False,
            run_mode="strict",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.worker = PersistentWorker(self.controller.store.root, self.service).start()
        self.addCleanup(self.worker.shutdown)
        self.addCleanup(self.service.close)
        self.runtime = WorkbenchRuntime(self.controller, self.service, self.worker)
        self.config = replace(
            OpenAIOrchestratorConfig.live_one_case(
                model="gpt-5.6-sol",
                architecture_profile="late_commitment_portfolio_v2",
            ),
            max_estimated_cost_usd=10.0,
            max_model_turns=8,
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root,
            task_id=self.task.task_id,
            config=self.config,
        )

    def facts(self):
        return {
            "literal_clauses": [self.task.request_text],
            "dimensions": [
                {
                    "name": "translation_distance",
                    "value": 2.0,
                    "unit": "mm",
                    "clause": self.task.request_text,
                }
            ],
            "feature_counts": [1],
            "preservation_clauses": ["preserve its volume"],
            "named_operations": ["move"],
            "explicit_relationships": ["left"],
            "unresolved_wording": [],
        }

    def hypothesis(self):
        return {
            "request_facts_id": "rq-000000",
            "interpretation": "Translate the sole body toward negative X.",
            "semantic_signature": {
                "target": "sole body",
                "operation": "TRANSFORM",
                "placement": "2 mm toward negative X",
                "orientation": "negative X",
                "extent": "whole body",
                "count": 1,
            },
            "confidence": "HIGH",
            "decision_materiality": "GEOMETRY_CHANGING",
            "evidence_ids": [],
            "contrasts": [],
        }

    @staticmethod
    def selection():
        return {
            "disposition": "SELECT",
            "summary": "The sole candidate matches the literal placement.",
            "request_reading": "Translate the sole box 2 mm left.",
            "uncertainty_dimensions": [],
            "strongest_missing_interpretation": None,
            "strongest_missing_interpretation_material": False,
            "selected_slot": "A",
            "required_alternative": None,
            "blocking_issues": [],
        }

    @staticmethod
    def verification():
        checks = {
            name: "PASS"
            for name in (
                "target",
                "operation",
                "placement",
                "orientation",
                "extent",
                "dimensions",
                "units",
                "count",
                "preservation",
                "structural_validity",
                "inherited_warnings",
                "literal_facts",
                "relationships",
                "functionality",
            )
        }
        return {
            "disposition": "ACCEPT",
            "summary": "Every required check passes for the exact candidate.",
            "check_results": checks,
            "blocking_issues": [],
            "inherited_issue_dispositions": [],
        }

    def test_external_reviewer_phases_finalize_without_engineer_finish_turn(self) -> None:
        transport = _Transport(
            [
                _call(
                    "solver-1",
                    "call-trial",
                    "python_exec",
                    {
                        "source": (
                            "trial = workspace.try_action(" 
                            "'translate', vector_mm=(-2.0, 0.0, 0.0))"
                        )
                    },
                ),
                _call("solver-2", "call-facts", "record_request_facts", self.facts()),
                _call(
                    "solver-3",
                    "call-hypothesis",
                    "record_provisional_hypothesis",
                    self.hypothesis(),
                ),
                _call(
                    "solver-4",
                    "call-portfolio",
                    "submit_candidate_portfolio",
                    {
                        "request_facts_id": "rq-000000",
                        "entries": [
                            {
                                "hypothesis_id": "h-000000",
                                "trial_id": "t-000000",
                                "evidence_ids": [],
                            }
                        ],
                        "preferred_trial_id": "t-000000",
                        "expansion_of": None,
                    },
                ),
                _review("selection-1", self.selection()),
                _review("verification-1", self.verification()),
            ]
        )
        orchestrator = OpenAIOrchestrator(
            self.runtime, self.config, self.ledger, transport=transport
        )

        result = orchestrator.run()

        self.assertTrue(
            result.success,
            {
                "result": result.to_data(),
                "requests": [
                    {
                        "metadata": item.get("metadata"),
                        "previous_response_id": item.get("previous_response_id"),
                    }
                    for item in transport.requests
                ],
                "events": [
                    json.loads(line)
                    for line in self.ledger.events_path.read_text().splitlines()
                    if '"kind": "tool_error_returned"' in line
                ],
            },
        )
        self.assertEqual(result.stop_reason, "finalized")
        self.assertEqual(result.response_count, 4)
        self.assertEqual(result.trial_count, 1)
        self.assertEqual(len(self.controller.snapshots), 2)
        self.assertIn("selection_reviewer", result.agent_usage)
        self.assertIn("verification_reviewer", result.agent_usage)
        self.assertGreater(result.agent_usage["selection_reviewer"]["input_tokens"], 0)
        self.assertGreater(result.agent_usage["verification_reviewer"]["input_tokens"], 0)
        phases = [
            request.get("metadata", {}).get("review_phase")
            for request in transport.requests
        ]
        self.assertEqual(phases.count("portfolio_selection"), 1)
        self.assertEqual(phases.count("trial_verification"), 1)
        reviewer_requests = [
            request
            for request in transport.requests
            if request.get("metadata", {}).get("review_phase")
        ]
        self.assertTrue(all("previous_response_id" not in item for item in reviewer_requests))
        solver_tool_names = {
            tool["name"] for tool in transport.requests[0]["tools"]
        }
        self.assertNotIn("finish_snapshot", solver_tool_names)

    def test_invalid_selection_response_still_submits_best_valid_candidate(
        self,
    ) -> None:
        rejected = {
            **self.selection(),
            "disposition": "REJECT_ALL",
            "selected_slot": None,
            "summary": "The candidate is not strictly reviewable.",
            "blocking_issues": ["The Reviewer rejected the portfolio."],
        }
        transport = _Transport(
            [
                _call(
                    "solver-1",
                    "call-trial",
                    "python_exec",
                    {
                        "source": (
                            "trial = workspace.try_action("
                            "'translate', vector_mm=(-2.0, 0.0, 0.0))"
                        )
                    },
                ),
                _call("solver-2", "call-facts", "record_request_facts", self.facts()),
                _call(
                    "solver-3",
                    "call-hypothesis",
                    "record_provisional_hypothesis",
                    self.hypothesis(),
                ),
                _call(
                    "solver-4",
                    "call-portfolio",
                    "submit_candidate_portfolio",
                    {
                        "request_facts_id": "rq-000000",
                        "entries": [
                            {
                                "hypothesis_id": "h-000000",
                                "trial_id": "t-000000",
                                "evidence_ids": [],
                            }
                        ],
                        "preferred_trial_id": "t-000000",
                        "expansion_of": None,
                    },
                ),
                _review("selection-reject", rejected),
                _review("selection-reject-again", rejected),
            ]
        )
        result = OpenAIOrchestrator(
            self.runtime, self.config, self.ledger, transport=transport
        ).run()

        self.assertTrue(result.success)
        self.assertTrue(result.submission_compatible)
        self.assertEqual(result.strict_outcome, "REVIEW_PROTOCOL_UNAVAILABLE")
        self.assertEqual(result.submission_outcome, "BEST_EFFORT")
        self.assertEqual(result.final_paths["trial_id"], "t-000000")
        self.assertTrue(Path(result.final_paths["step"]).is_file())
        settings = json.loads(Path(result.final_paths["settings"]).read_text())
        self.assertFalse(settings["failed_run"])
        self.assertEqual(settings["semantic_outcome"], "BEST_EFFORT")


if __name__ == "__main__":
    unittest.main()
