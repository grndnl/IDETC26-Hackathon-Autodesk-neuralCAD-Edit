from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.budget import BudgetGuard
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig, UsageTotals
from src.cad_workbench.openai_orchestrator import OpenAIOrchestrator
from src.cad_workbench.run_ledger import RunLedger
from src.cad_workbench.runtime import WorkbenchRuntime
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.render_fakes import install_fast_rendering
from tests.cad_workbench.test_interpretation_session import scout_report
from tests.cad_workbench.test_intent import minimal_v2_ledger


def usage(input_tokens: int = 100, cached_tokens: int = 20, output_tokens: int = 50):
    return SimpleNamespace(
        input_tokens=input_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def function_call(response_id: str, call_id: str, name: str, arguments: str):
    return response(
        response_id,
        [
            SimpleNamespace(
                type="function_call",
                id=f"item-{call_id}",
                call_id=call_id,
                name=name,
                arguments=arguments,
            )
        ],
    )


def assistant(
    response_id: str, text: str = "I am finished.", *, token_usage=None
):
    return response(
        response_id,
        [
            SimpleNamespace(
                type="message",
                id=f"item-{response_id}",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
        token_usage=token_usage,
    )


def critic_response(
    response_id: str = "resp-critic",
    recommendation: str = "finalize",
    *,
    findings: list[dict[str, object]] | None = None,
    finding_dispositions: list[dict[str, object]] | None = None,
    question_dispositions: list[dict[str, object]] | None = None,
    obligation_dispositions: list[dict[str, object]] | None = None,
    critic_evidence_id: str = "cr-000000",
):
    status = "RESOLVED" if recommendation == "finalize" else "OPEN"
    default_obligations = [
        {
            "obligation_id": obligation_id,
            "status": status,
            "selected_alternative_id": None,
            "rejected_alternative_ids": [],
            "evidence_ids": [critic_evidence_id] if status == "RESOLVED" else [],
            "attempted_evidence_ids": ["s-000001"],
            "evidence_grade": "MODEL_JUDGMENT",
            "limitations": [],
        }
        for obligation_id in (
            "contract-request-whole-000000",
            "contract-harness-preserve-outside-scope",
        )
    ]
    question_obligations = [
        {
            "obligation_id": f"legacy-{item['question_id']}",
            "status": "RESOLVED" if item["status"] == "CLOSED" else "OPEN",
            "selected_alternative_id": item["selected_alternative_id"],
            "rejected_alternative_ids": item["rejected_alternative_ids"],
            "evidence_ids": (
                [critic_evidence_id] if item["status"] == "CLOSED" else []
            ),
            "attempted_evidence_ids": item["evidence_ids"],
            "evidence_grade": "MODEL_JUDGMENT",
            "limitations": [],
        }
        for item in (question_dispositions or [])
    ]
    return assistant(
        response_id,
        json.dumps(
            {
                "recommendation": recommendation,
                "summary": "The candidate is consistent with the request evidence.",
                "intent_interpretation": "Move the requested box.",
                "target_selection": "The sole body is the target.",
                "constraint_satisfaction": "The requested edit is present.",
                "functional_plausibility": "No additional behavior is material.",
                "ambiguity_resolution": "No material alternative remains unresolved.",
                "unrelated_geometry_preservation": "No unrelated geometry changed.",
                "strongest_alternative": "No materially distinct target exists.",
                "missing_evidence": [],
                "findings": findings or [],
                "finding_dispositions": finding_dispositions or [],
                "question_dispositions": question_dispositions or [],
                "new_obligations": [],
                "obligation_dispositions": (
                    [*default_obligations, *question_obligations]
                    if obligation_dispositions is None
                    else obligation_dispositions
                ),
            }
        ),
    )


def legacy_live_config(*, run_mode: str = "strict") -> OpenAIOrchestratorConfig:
    return OpenAIOrchestratorConfig.live_one_case(
        model="gpt-5.6-terra",
        run_mode=run_mode,
        architecture_profile="legacy",
    )


def minimal_candidate_response(
    response_id: str,
    verdict: str = "FINALIZE",
    *,
    issues: list[dict[str, object]] | None = None,
    checks: dict[str, str] | None = None,
):
    return assistant(
        response_id,
        json.dumps(
            {
                "verdict": verdict,
                "summary": "The exact candidate was reviewed against the decision.",
                "operation_receipt_conversion": "NOT_APPLICABLE",
                "issues": [] if issues is None else issues,
                "checks": checks
                or {
                    "explicit_dimensions": "NOT_APPLICABLE",
                    "feature_count": "NOT_APPLICABLE",
                    "preservation": "PASS",
                    "structural_validity": "PASS",
                },
            }
        ),
    )


def response(response_id: str, output: list[object], *, status: str = "completed", token_usage=None):
    return SimpleNamespace(
        id=response_id,
        status=status,
        output=output,
        usage=token_usage or usage(),
        incomplete_details=None,
    )


class ScriptedTransport:
    def __init__(self, responses, *, after_call=None) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []
        self.after_call = after_call

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        result = next(self.responses)
        if self.after_call is not None:
            self.after_call(len(self.requests))
        return result


class RaisingTransport:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.requests = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        raise self.error


class OpenAIOrchestratorTests(unittest.TestCase):
    def setUp(self) -> None:
        install_fast_rendering(self)

    def assert_failed_packet(self, result) -> None:
        settings_path = Path(result.final_paths["settings"])
        self.assertTrue(settings_path.is_file())
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        self.assertTrue(settings["failed_run"])
        self.assertIsNone(settings["filename"])
        self.assertNotIn("step", result.final_paths)
        self.assertNotIn("stl", result.final_paths)
        workbench = json.loads(
            Path(result.final_paths["workbench"]).read_text(encoding="utf-8")
        )
        self.assertEqual(workbench["stop_reason"], result.stop_reason)
        self.assertEqual(
            workbench["last_accepted_snapshot_id"], result.selected_snapshot_id
        )

    def _make_orchestrator(
        self,
        transport,
        *,
        config: OpenAIOrchestratorConfig | None = None,
        clock=None,
        require_intent: bool = False,
        service_run_mode: str | None = None,
        task_request: str = "Move the box.",
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        task = TaskSpec("orchestration-task", task_request, "edit", "box", start)
        selected_config = config or legacy_live_config()
        if require_intent and config is None:
            selected_config = replace(
                selected_config, interpretation_scout_enabled=False
            )
        if not require_intent:
            selected_config = replace(selected_config, run_mode="off")
        guard = BudgetGuard(
            max_trials=selected_config.max_candidate_trials,
            max_renders=selected_config.max_interactive_renders,
            max_wall_time_seconds=selected_config.max_wall_time_seconds,
            **({} if clock is None else {"clock": clock}),
        )
        controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        service = WorkbenchService(
            controller,
            viewport_size=(64, 64),
            budget_guard=guard,
            allow_worker_finish=False,
            run_mode=service_run_mode or selected_config.run_mode,
            architecture_profile=selected_config.architecture_profile,
        )
        worker = PersistentWorker(
            controller.store.root,
            service,
            response_timeout_seconds=selected_config.worker_timeout_seconds,
        ).start()
        self.addCleanup(service.close)
        runtime = WorkbenchRuntime(controller, service, worker)
        self.addCleanup(lambda: runtime.worker.shutdown())
        ledger = RunLedger.initialize(
            controller.store.root,
            task_id=task.task_id,
            config=selected_config,
        )
        orchestrator = OpenAIOrchestrator(
            runtime,
            selected_config,
            ledger,
            transport=transport,
        )
        return orchestrator, runtime, ledger

    def test_orchestrator_rejects_runtime_run_mode_mismatch(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "run_mode_mismatch"):
            self._make_orchestrator(
                ScriptedTransport([]),
                require_intent=True,
                service_run_mode="off",
            )

    def test_fresh_scout_precedes_solver_and_is_attached_as_advisory_evidence(self) -> None:
        config = replace(
            legacy_live_config(),
            interpretation_scout_enabled=True,
        )
        transport = ScriptedTransport(
            [
                assistant("scout-1", json.dumps(scout_report())),
                assistant("solver-1"),
                assistant("solver-2"),
            ]
        )
        orchestrator, runtime, ledger = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_stopped_without_finalizing")
        self.assertEqual(result.response_count, 2)
        self.assertEqual(result.usage.input_tokens, 300)
        scout_request, solver_request = transport.requests[:2]
        self.assertNotIn("previous_response_id", scout_request)
        self.assertNotIn("previous_response_id", solver_request)
        self.assertEqual(
            scout_request["text"]["format"]["name"],
            "cad_interpretation_scout",
        )
        scout_tools = {tool["name"] for tool in scout_request["tools"]}
        self.assertIn("critic_list_entities", scout_tools)
        self.assertNotIn("python_exec", scout_tools)
        observation = json.loads(solver_request["input"][0]["content"][0]["text"])
        self.assertEqual(
            observation["interpretation_scout"]["evidence_id"], "sc-000000"
        )
        self.assertTrue(
            observation["interpretation_scout"]["report"]["ambiguity"]["material"]
        )
        self.assertTrue(
            (runtime.controller.store.root / "interpretation/sc-000000/report.json").is_file()
        )
        kinds = [
            json.loads(line)["kind"]
            for line in ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("scout_api_request", kinds)
        self.assertIn("scout_api_response", kinds)

    @patch(
        "src.cad_workbench.interpretation_session.build_scout_input",
        return_value=([{"role": "user", "content": []}], {"views": []}),
    )
    def test_failed_scout_preserves_paid_usage_in_terminal_result(self, _input) -> None:
        invalid = scout_report()
        invalid["geometric_hypotheses"][1]["semantic_signature"] = dict(
            invalid["geometric_hypotheses"][0]["semantic_signature"]
        )
        config = replace(
            legacy_live_config(),
            interpretation_scout_enabled=True,
        )
        transport = ScriptedTransport(
            [assistant("scout-invalid", json.dumps(invalid))]
        )
        orchestrator, _, _ = self._make_orchestrator(
            transport,
            config=config,
            require_intent=True,
        )

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "scout_failed")
        self.assertEqual(len(transport.requests), 2, result.to_data())
        self.assertEqual(result.usage.input_tokens, 100)
        self.assertGreater(result.estimated_cost_usd, 0.0)

    def test_first_request_contains_exact_profile_tools_and_starting_image(self) -> None:
        transport = ScriptedTransport([assistant("resp-1"), assistant("resp-2")])
        orchestrator, _, _ = self._make_orchestrator(transport)

        orchestrator.run()

        request = transport.requests[0]
        self.assertEqual(request["model"], "gpt-5.6-terra")
        self.assertEqual(request["reasoning"], {"effort": "high", "summary": "auto"})
        self.assertFalse(request["parallel_tool_calls"])
        self.assertTrue(request["store"])
        self.assertNotIn("previous_response_id", request)
        self.assertTrue(
            any(
                part["type"] == "input_image"
                for part in request["input"][0]["content"]
            )
        )

    def test_minimal_profile_selects_minimal_prompt_tools_and_observation(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        transport = ScriptedTransport([assistant("resp-1"), assistant("resp-2")])
        orchestrator, _, _ = self._make_orchestrator(transport, config=config)

        orchestrator.run()

        request = transport.requests[0]
        self.assertEqual(
            request["metadata"]["prompt_version"],
            "openai-cad-workbench-minimal-adaptive-v3",
        )
        self.assertIn("canonical EditDecision", request["instructions"])
        names = {tool["name"] for tool in request["tools"]}
        self.assertIn("record_edit_decision", names)
        observation = json.loads(request["input"][0]["content"][0]["text"])
        self.assertEqual(observation["architecture_profile"], "minimal_adaptive")
        self.assertNotIn("intent_ledger", observation)
        self.assertNotIn("interpretation_scout", observation)

    def test_minimal_material_decision_runs_fresh_challenge_and_returns_feedback(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        decision = {
            "target": "button on the front face",
            "operation": "place",
            "parameters": [],
            "placement": "upper right quadrant",
            "orientation": None,
            "extent": None,
            "feature_count": 1,
            "preservation": ["preserve unrelated geometry"],
            "material_choices": [],
            "evidence_ids": ["s-000000"],
            "limitations": ["No exact offset was supplied."],
        }
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1",
                    "call-decision",
                    "record_edit_decision",
                    json.dumps(decision),
                ),
                assistant(
                    "resp-decision-critic",
                    json.dumps(
                        {
                            "verdict": "ACCEPT",
                            "summary": "The placement interpretation is supported.",
                            "issues": [],
                            "omitted_dimensions": [],
                        }
                    ),
                ),
                assistant("resp-2"),
                assistant("resp-3"),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport,
            config=config,
            task_request="Place the button approximately near the upper right corner.",
        )

        orchestrator.run()

        self.assertEqual(
            transport.requests[1]["text"]["format"]["name"],
            "cad_decision_critic",
        )
        self.assertNotIn("previous_response_id", transport.requests[1])
        feedback_items = transport.requests[2]["input"]
        feedback = json.loads(feedback_items[1]["content"][0]["text"])
        self.assertEqual(feedback["observation_type"], "decision_critic_feedback")
        self.assertEqual(feedback["result"]["status"], "ACCEPTED")
        self.assertTrue(
            (
                runtime.controller.store.root
                / "decisions/revisions/d-000000/interpretation/dc-000000/review.json"
            ).is_file()
        )

    def test_minimal_revised_decision_binds_feedback_and_reaches_finalization(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        initial_decision = {
            "target": "the sole box body",
            "operation": "translate",
            "parameters": ["vector=(0,1,0)"],
            "placement": "one unit along +Y",
            "orientation": None,
            "extent": "whole body",
            "feature_count": None,
            "preservation": ["preserve shape and topology"],
            "material_choices": [],
            "evidence_ids": ["s-000000"],
            "limitations": [],
        }
        revised_decision = {
            **initial_decision,
            "parameters": ["vector=(1,0,0)"],
            "placement": "one unit along +X",
            "evidence_ids": ["s-000000", "dc-000000"],
        }
        issue = {
            "issue_id": "issue-axis",
            "dimension": "PLACEMENT",
            "severity": "BLOCKING",
            "message": "The request specifies +X, not +Y.",
            "suggested_change": "Revise the decision to translate along +X.",
        }
        edit_source = (
            "trial = workspace.try_action('translate', vector=(1, 0, 0))\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1",
                    "call-decision-1",
                    "record_edit_decision",
                    json.dumps(initial_decision),
                ),
                assistant(
                    "resp-decision-critic-1",
                    json.dumps(
                        {
                            "verdict": "REVISE",
                            "summary": "The placement conflicts with the request.",
                            "issues": [issue],
                            "omitted_dimensions": [],
                        }
                    ),
                ),
                function_call(
                    "resp-2",
                    "call-decision-2",
                    "record_edit_decision",
                    json.dumps(revised_decision),
                ),
                assistant(
                    "resp-decision-critic-2",
                    json.dumps(
                        {
                            "verdict": "ACCEPT",
                            "summary": "The revised placement matches the request.",
                            "issues": [],
                            "omitted_dimensions": [],
                        }
                    ),
                ),
                function_call(
                    "resp-3",
                    "call-edit",
                    "python_exec",
                    json.dumps({"source": edit_source}),
                ),
                function_call(
                    "resp-4",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                minimal_candidate_response("resp-candidate-critic"),
                function_call(
                    "resp-5",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport,
            config=config,
            require_intent=True,
            task_request="Move the box approximately one unit toward its right side.",
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        self.assertEqual(result.stop_reason, "finalized")
        revised = runtime.service.edit_decisions.read("d-000001")
        self.assertEqual(revised.interpretation_review_id, "dc-000000")
        self.assertIn("dc-000000", revised.evidence_ids)
        self.assertEqual(
            json.loads(transport.requests[2]["input"][1]["content"][0]["text"])[
                "result"
            ]["status"],
            "REVISION_REQUIRED",
        )

    def test_minimal_strict_path_finalizes_without_legacy_semantic_authority(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        decision = {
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
        edit_source = (
            "trial = workspace.try_action('translate', vector=(1, 0, 0))\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-decision", "record_edit_decision", json.dumps(decision)
                ),
                function_call(
                    "resp-2", "call-edit", "python_exec", json.dumps({"source": edit_source})
                ),
                function_call(
                    "resp-3",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                minimal_candidate_response("resp-critic"),
            ]
        )
        orchestrator, runtime, ledger = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        self.assertEqual(result.stop_reason, "finalized")
        settings = json.loads(Path(result.final_paths["settings"]).read_text())
        workbench = json.loads(Path(result.final_paths["workbench"]).read_text())
        self.assertEqual(settings["semantic_outcome"], "VERIFIED")
        self.assertEqual(
            workbench["semantic_finalization"]["decision_revision_id"],
            "d-000001",
        )
        self.assertIsNone(runtime.controller.intent.current_revision)
        self.assertEqual(
            [item["state"] for item in result.finalization_state_history],
            ["FINALIZED"],
        )
        events = [
            json.loads(line)
            for line in ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        stage_events = [
            event
            for event in events
            if event.get("kind") == "orchestration_stage_metrics"
        ]
        self.assertEqual(
            stage_events,
            [
                {
                    "kind": "orchestration_stage_metrics",
                    "metrics": result.stage_metrics,
                }
            ],
        )

    def test_minimal_submission_fails_closed_when_review_contract_is_unavailable(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive",
            run_mode="submission",
        )
        decision = {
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
        edit_source = (
            "trial = workspace.try_action('translate', vector=(1, 0, 0))\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        invalid = assistant("critic-invalid-1", json.dumps({"verdict": "FINALIZE"}))
        invalid_again = assistant(
            "critic-invalid-2", json.dumps({"verdict": "FINALIZE"})
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-decision", "record_edit_decision", json.dumps(decision)
                ),
                function_call(
                    "resp-2", "call-edit", "python_exec", json.dumps({"source": edit_source})
                ),
                function_call(
                    "resp-3",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                invalid,
                invalid_again,
                function_call(
                    "resp-4",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertFalse(result.success, result.to_data())
        self.assertEqual(result.stop_reason, "critic_failed")
        self.assertEqual(result.error["code"], "critic_review_unavailable")
        self.assertEqual(
            result.finalization_state_history[-1]["state"],
            "REVIEW_REQUIRED",
        )
        self.assertEqual(result.critic_contract_corrections, 1)

    def test_minimal_critic_allows_one_repair_and_rereviews_exact_new_candidate(self) -> None:
        config = OpenAIOrchestratorConfig.live_one_case(
            architecture_profile="minimal_adaptive"
        )
        decision = {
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
        first_edit = (
            "trial = workspace.try_action('translate', vector=(0, 1, 0))\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        repair_edit = (
            "trial = workspace.try_action('translate', vector=(1, -1, 0))\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        issue = {
            "issue_id": "issue-axis",
            "category": "PLACEMENT",
            "severity": "BLOCKING",
            "message": "The first candidate moved along +Y instead of +X.",
            "suggested_change": "Move the body to the requested +X position.",
        }
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-decision", "record_edit_decision", json.dumps(decision)
                ),
                function_call(
                    "resp-2", "call-edit-1", "python_exec", json.dumps({"source": first_edit})
                ),
                function_call(
                    "resp-3",
                    "call-review-1",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                minimal_candidate_response(
                    "resp-critic-1", "REVISE", issues=[issue]
                ),
                function_call(
                    "resp-4", "call-edit-2", "python_exec", json.dumps({"source": repair_edit})
                ),
                function_call(
                    "resp-5",
                    "call-review-2",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000002"}',
                ),
                minimal_candidate_response("resp-critic-2"),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        self.assertEqual(result.selected_snapshot_id, "s-000002")
        first = json.loads(
            (runtime.controller.store.root / "critic/cr-000000/review.json").read_text()
        )
        second = json.loads(
            (runtime.controller.store.root / "critic/cr-000001/review.json").read_text()
        )
        self.assertEqual(
            (first["candidate_snapshot_id"], first["decision_revision_id"]),
            ("s-000001", "d-000001"),
        )
        self.assertEqual(
            (second["candidate_snapshot_id"], second["decision_revision_id"]),
            ("s-000002", "d-000002"),
        )
        self.assertEqual(
            [item["state"] for item in result.finalization_state_history],
            ["REVISION_REQUIRED", "FINALIZED"],
        )

    def test_tool_outputs_continue_by_response_id_and_attach_new_render(self) -> None:
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1",
                    "call-render",
                    "python_eval",
                    '{"expression":"view.standard(\\"front\\")"}',
                ),
                assistant("resp-2"),
                assistant("resp-3"),
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(transport)

        orchestrator.run()

        second = transport.requests[1]
        self.assertEqual(second["previous_response_id"], "resp-1")
        self.assertEqual(second["input"][0]["type"], "function_call_output")
        self.assertTrue(
            any(
                part.get("type") == "input_image"
                for item in second["input"]
                if item.get("role") == "user"
                for part in item["content"]
            )
        )

    def test_worker_timeout_is_recoverable_on_the_next_model_turn(self) -> None:
        config = replace(
            legacy_live_config(),
            run_mode="off",
            interpretation_scout_enabled=False,
            worker_timeout_seconds=0.2,
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1",
                    "call-timeout",
                    "python_exec",
                    json.dumps({"source": "while True:\n    pass"}),
                ),
                function_call(
                    "resp-2",
                    "call-recovered",
                    "python_eval",
                    json.dumps({"expression": "40 + 2"}),
                ),
                assistant("resp-3"),
                assistant("resp-4"),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport,
            config=config,
        )
        old_kernel_id = runtime.worker.kernel_id

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_stopped_without_finalizing")
        self.assertNotEqual(runtime.worker.kernel_id, old_kernel_id)
        timeout_output = json.loads(transport.requests[1]["input"][0]["output"])
        self.assertEqual(timeout_output["error"]["code"], "worker_timeout_recovered")
        recovered_output = json.loads(transport.requests[2]["input"][0]["output"])
        self.assertEqual(recovered_output["result"]["value"], 42)

    def test_success_requires_finish_tool_and_required_packet(self) -> None:
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-edit", "python_exec", json.dumps({"source": source})
                ),
                function_call(
                    "resp-2",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response(),
                function_call(
                    "resp-3",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        self.assertEqual(result.stop_reason, "finalized")
        self.assertTrue(result.submission_compatible)
        self.assertEqual(result.selected_snapshot_id, "s-000001")
        self.assertTrue(result.final_paths["step"].endswith("tmp.step"))
        self.assertEqual(
            len(
                list(
                    Path(result.final_paths["settings"]).parent.glob("tmp_*.png")
                )
            ),
            7,
        )
        settings = json.loads(Path(result.final_paths["settings"]).read_text())
        workbench = json.loads(Path(result.final_paths["workbench"]).read_text())
        self.assertEqual(settings["semantic_outcome"], "VERIFIED")
        self.assertEqual(
            workbench["semantic_finalization"]["outcome"], "VERIFIED"
        )
        self.assertEqual(
            [item["state"] for item in result.finalization_state_history],
            ["REVIEW_REQUIRED", "FINALIZED"],
        )
        self.assertEqual(result.responsible_terminal_phase, "finalize")
        self.assertEqual(result.critic_contract_corrections, 0)
        self.assertIsNotNone(result.last_progress_event)
        self.assertEqual(
            result.recovery_budget["max_output_tokens"],
            orchestrator.config.recovery_max_output_tokens,
        )

    def test_submission_rejects_unverified_selection_without_declared_alternatives(
        self,
    ) -> None:
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        dispositions = [
            {
                "obligation_id": "contract-request-whole-000000",
                "status": "UNVERIFIED_SELECTION",
                "selected_alternative_id": None,
                "rejected_alternative_ids": [],
                "evidence_ids": ["cr-000000"],
                "attempted_evidence_ids": ["s-000001"],
                "evidence_grade": "MODEL_JUDGMENT",
                "limitations": ["the request admits materially different targets"],
            },
            {
                "obligation_id": "contract-harness-preserve-outside-scope",
                "status": "RESOLVED",
                "selected_alternative_id": None,
                "rejected_alternative_ids": [],
                "evidence_ids": ["cr-000000"],
                "attempted_evidence_ids": ["s-000001"],
                "evidence_grade": "MODEL_JUDGMENT",
                "limitations": [],
            },
        ]
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-edit", "python_exec", json.dumps({"source": source})
                ),
                function_call(
                    "resp-2",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response(
                    recommendation="select_unverified",
                    obligation_dispositions=dispositions,
                ),
                function_call(
                    "resp-3",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        config = replace(
            legacy_live_config(run_mode="submission"),
            interpretation_scout_enabled=False,
        )
        orchestrator, _, _ = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "critic_failed")
        self.assertNotEqual(
            json.loads(Path(result.final_paths["settings"]).read_text()).get(
                "semantic_outcome"
            ),
            "UNVERIFIED_SELECTION",
        )

    def test_off_mode_cannot_emit_submission_success(self) -> None:
        source = (
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-edit", "python_exec", json.dumps({"source": source})
                ),
                function_call(
                    "resp-2",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "development_mode_not_submittable")
        self.assertEqual(result.run_mode, "off")
        self.assertFalse(result.submission_compatible)
        self.assertTrue(Path(result.final_paths["step"]).is_file())

    def test_first_finish_runs_fresh_high_reasoning_critic_and_defers(self) -> None:
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-edit", "python_exec", json.dumps({"source": source})
                ),
                function_call(
                    "resp-2",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response(),
                function_call(
                    "resp-3",
                    "call-finish",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, runtime, ledger = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        critic_request = transport.requests[2]
        self.assertEqual(critic_request["model"], "gpt-5.6-terra")
        self.assertEqual(critic_request["reasoning"]["effort"], "high")
        self.assertNotIn("previous_response_id", critic_request)
        critic_tool_names = {tool["name"] for tool in critic_request["tools"]}
        self.assertIn("critic_render", critic_tool_names)
        self.assertTrue(
            critic_tool_names.isdisjoint(
                {"python_exec", "python_eval", "workbench_status", "finish_snapshot"}
            )
        )
        self.assertEqual(
            critic_request["text"]["format"]["name"],
            "cad_candidate_critic_decision",
        )
        self.assertGreaterEqual(
            sum(
                part.get("type") == "input_image"
                for item in critic_request["input"]
                for part in item.get("content", [])
            ),
            2,
        )
        solver_after_review = transport.requests[3]
        self.assertEqual(solver_after_review["previous_response_id"], "resp-2")
        deferred = json.loads(solver_after_review["input"][0]["output"])
        self.assertTrue(deferred["result"]["finalization_deferred"])
        self.assertEqual(
            deferred["result"]["critic_review"]["recommendation"], "finalize"
        )
        self.assertTrue((runtime.controller.store.root / "critic/review.json").is_file())
        artifact = json.loads(
            (runtime.controller.store.root / "critic/review.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(artifact["evidence_id"], "cr-000000")
        kinds = [
            json.loads(line)["kind"]
            for line in ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertIn("critic_api_request", kinds)
        self.assertIn("critic_api_response", kinds)

    def test_optional_phase_checkpoint_starts_fresh_after_promotion(self) -> None:
        config = replace(
            legacy_live_config(),
            interpretation_scout_enabled=False,
            phase_checkpoints_enabled=True,
        )
        edit_source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-checkpoint",
                    "call-edit",
                    "python_exec",
                    json.dumps({"source": edit_source}),
                ),
                assistant("solver-after-checkpoint"),
                assistant("solver-reminder"),
            ]
        )
        orchestrator, runtime, ledger = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_stopped_without_finalizing")
        second_request = transport.requests[1]
        self.assertNotIn("previous_response_id", second_request)
        checkpoint = json.loads(second_request["input"][0]["content"][0]["text"])
        self.assertEqual(checkpoint["observation_type"], "phase_checkpoint")
        self.assertEqual(checkpoint["reason"], "accepted_candidate")
        events = [
            json.loads(line)
            for line in ledger.events_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(
            any(item.get("kind") == "phase_checkpoint_started" for item in events)
        )

    def test_adverse_v4_critic_requires_later_resolving_critic(self) -> None:
        edit_source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1",
                    "call-edit",
                    "python_exec",
                    json.dumps({"source": edit_source}),
                ),
                function_call(
                    "resp-2",
                    "call-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response(recommendation="revise"),
                function_call(
                    "resp-3",
                    "call-second-review",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response(
                    "critic-second",
                    recommendation="finalize",
                    critic_evidence_id="cr-000001",
                ),
                function_call(
                    "resp-4",
                    "call-final",
                    "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        decision = json.loads(
            (runtime.controller.store.root / "intent" / "final_decision.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(decision["candidate_revision_id"], "i-000000")
        self.assertEqual(decision["final_revision_id"], "i-000000")
        self.assertEqual(decision["critic_evidence_id"], "cr-000001")
        self.assertEqual(decision["critic_recommendation"], "finalize")
        self.assertEqual(decision["response_kind"], "critic_agreement")
        self.assertIsNone(decision["override_id"])

    def test_open_blocker_is_returned_then_closed_only_by_later_critic(self) -> None:
        edit_source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        blocker = {
            "severity": "high",
            "category": "target",
            "description": "The component referent is not yet discriminated.",
            "suggested_check": "Compare component-level bounds.",
            "blocking": True,
            "intent_strength": "STRONGLY_IMPLIED",
            "claim_requiring_resolution": "The edit targets the requested component.",
            "unresolved_alternatives": ["component A", "component B"],
            "required_resolution": "Provide discriminating geometric evidence.",
            "supporting_evidence": ["s-000001"],
        }
        disposition = {
            "finding_id": "cr-000000-f-000",
            "status": "CLOSED",
            "rationale": "The subsequent component bounds resolve the referent.",
            "evidence": ["s-000001"],
            "replacement_finding_id": None,
        }
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-edit", "python_exec", json.dumps({"source": edit_source})
                ),
                function_call(
                    "resp-2", "call-review", "finish_snapshot", '{"snapshot_id":"s-000001"}'
                ),
                critic_response("critic-first", "revise", findings=[blocker]),
                function_call(
                    "resp-3", "call-review-again", "finish_snapshot", '{"snapshot_id":"s-000001"}'
                ),
                critic_response(
                    "critic-second",
                    "finalize",
                    finding_dispositions=[disposition],
                    critic_evidence_id="cr-000001",
                    obligation_dispositions=[
                        *[
                            {
                                "obligation_id": obligation_id,
                                "status": "RESOLVED",
                                "selected_alternative_id": None,
                                "rejected_alternative_ids": [],
                                "evidence_ids": ["cr-000001"],
                                "attempted_evidence_ids": ["s-000001"],
                                "evidence_grade": "MODEL_JUDGMENT",
                                "limitations": [],
                            }
                            for obligation_id in (
                                "contract-request-whole-000000",
                                "contract-harness-preserve-outside-scope",
                            )
                        ],
                        {
                            "obligation_id": "legacy-cr-000000-f-000",
                            "status": "RESOLVED",
                            "selected_alternative_id": None,
                            "rejected_alternative_ids": ["component A", "component B"],
                            "evidence_ids": ["cr-000001"],
                            "attempted_evidence_ids": ["s-000001"],
                            "evidence_grade": "MODEL_JUDGMENT",
                            "limitations": [],
                        },
                    ],
                ),
                function_call(
                    "resp-4", "call-final", "finish_snapshot", '{"snapshot_id":"s-000001"}'
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        first_deferred = json.loads(transport.requests[3]["input"][0]["output"])
        self.assertEqual(
            first_deferred["result"]["open_blocking_findings"][0]["finding_id"],
            "cr-000000-f-000",
        )
        first = runtime.service.read_evidence("cr-000000")
        second = runtime.service.read_evidence("cr-000001")
        self.assertEqual(len(first["finding_state"]["open_blocking_findings"]), 1)
        self.assertEqual(second["finding_state"]["open_blocking_findings"], [])

    def test_materially_revised_snapshot_gets_fresh_exact_critic(self) -> None:
        first_edit = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "first = workspace.keep(trial.trial_id)"
        )
        revised_edit = (
            "import json\n"
            "ledger = json.loads(intent_path.read_text())\n"
            "ledger['hypotheses'][0]['supporting_claims'].append({"
            "'claim': 'A prior critic requested revision.', "
            "'evidence_ids': ['cr-000000'], 'limitations': []})\n"
            "ledger['hypotheses'][0]['rationale']['claim'] = "
            "'Revised after exact critic.'\n"
            "intent_path.write_text(json.dumps(ledger))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('translate', vector=(1, 0, 0))\n"
            "second = workspace.keep(trial.trial_id)"
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-first", "python_exec",
                    json.dumps({"source": first_edit}),
                ),
                function_call(
                    "resp-2", "call-review-first", "finish_snapshot",
                    '{"snapshot_id":"s-000001"}',
                ),
                critic_response("critic-first", recommendation="revise"),
                function_call(
                    "resp-3", "call-revise", "python_exec",
                    json.dumps({"source": revised_edit}),
                ),
                function_call(
                    "resp-4", "call-review-second", "finish_snapshot",
                    '{"snapshot_id":"s-000002"}',
                ),
                critic_response(
                    "critic-second",
                    recommendation="finalize",
                    critic_evidence_id="cr-000001",
                ),
                function_call(
                    "resp-5", "call-final", "finish_snapshot",
                    '{"snapshot_id":"s-000002"}',
                ),
            ]
        )
        orchestrator, runtime, _ = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success, result.to_data())
        critic_root = runtime.controller.store.root / "critic"
        first = json.loads(
            (critic_root / "cr-000000" / "review.json").read_text()
        )
        second = json.loads(
            (critic_root / "cr-000001" / "review.json").read_text()
        )
        self.assertEqual(first["candidate_snapshot_id"], "s-000001")
        self.assertEqual(second["candidate_snapshot_id"], "s-000002")
        decision = json.loads(
            (runtime.controller.store.root / "intent/final_decision.json").read_text()
        )
        self.assertEqual(decision["selected_snapshot_id"], "s-000002")
        self.assertEqual(decision["critic_evidence_id"], "cr-000001")

    def test_second_assistant_only_response_stops_without_finalizing(self) -> None:
        transport = ScriptedTransport([assistant("resp-1"), assistant("resp-2")])
        orchestrator, _, _ = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_stopped_without_finalizing")
        self.assertIn("finish_snapshot", transport.requests[1]["input"][0]["content"][0]["text"])

    def test_no_progress_after_minimal_revision_is_attributed_to_critic(self) -> None:
        orchestrator, runtime, _ = self._make_orchestrator(ScriptedTransport([]))
        with patch.object(
            runtime.service,
            "latest_critic_evidence",
            return_value={
                "status": "REVISION_REQUIRED",
                "model_review": {"verdict": "REVISE"},
            },
        ):
            reason = orchestrator._no_progress_stop_reason()

        self.assertEqual(reason, "strict_blocked_by_critic")

    def test_successful_tool_progress_resets_the_prose_reminder_episode(self) -> None:
        transport = ScriptedTransport(
            [
                assistant("resp-1"),
                function_call("resp-2", "call-status", "workbench_status", "{}"),
                assistant("resp-3"),
                assistant("resp-4"),
            ]
        )
        orchestrator, _, ledger = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_stopped_without_finalizing")
        self.assertEqual(result.response_count, 4)
        events = [json.loads(line) for line in ledger.events_path.read_text().splitlines()]
        self.assertTrue(
            any(item.get("kind") == "meaningful_tool_progress" for item in events)
        )

    def test_model_turn_budget_stops_before_an_extra_request(self) -> None:
        config = replace(
            legacy_live_config(), max_model_turns=1
        )
        transport = ScriptedTransport(
            [
                function_call(
                    "resp-1", "call-status", "workbench_status", "{}"
                )
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(transport, config=config)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "model_turn_budget_exhausted")
        self.assertEqual(len(transport.requests), 1)

    def test_live_profile_does_not_stop_at_twenty_turns(self) -> None:
        source = (
            "import json\n"
            f"intent_path.write_text(json.dumps({minimal_v2_ledger()!r}))\n"
            "intent.commit_draft()\n"
            "trial = workspace.try_action('noop_probe')\n"
            "accepted = workspace.keep(trial.trial_id)"
        )
        responses = [
            function_call(
                "resp-1",
                "call-edit",
                "python_exec",
                json.dumps({"source": source}),
            )
        ]
        responses.extend(
            function_call(
                f"resp-{turn}",
                f"call-status-{turn}",
                "workbench_status",
                "{}",
            )
            for turn in range(2, 22)
        )
        responses.append(
            function_call(
                "resp-22",
                "call-review",
                "finish_snapshot",
                '{"snapshot_id":"s-000001"}',
            )
        )
        responses.append(critic_response())
        responses.append(
            function_call(
                "resp-23",
                "call-finish",
                "finish_snapshot",
                '{"snapshot_id":"s-000001"}',
            )
        )
        transport = ScriptedTransport(responses)
        orchestrator, _, _ = self._make_orchestrator(
            transport, require_intent=True
        )

        result = orchestrator.run()

        self.assertTrue(result.success)
        self.assertEqual(result.stop_reason, "finalized")
        self.assertEqual(result.response_count, 23)
        self.assertEqual(len(transport.requests), 24)

    def test_estimated_cost_budget_is_enforced_after_usage_arrives(self) -> None:
        config = replace(
            legacy_live_config(), max_estimated_cost_usd=0.02
        )
        costly = response(
            "resp-1",
            [],
            token_usage=usage(input_tokens=0, cached_tokens=0, output_tokens=2_000),
        )
        transport = ScriptedTransport([costly])
        orchestrator, _, _ = self._make_orchestrator(transport, config=config)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "estimated_cost_budget_exhausted")
        self.assertEqual(len(transport.requests), 1)
        self.assertGreater(transport.requests[0]["max_output_tokens"], 0)
        self.assertLess(
            transport.requests[0]["max_output_tokens"],
            config.max_output_tokens_per_turn,
        )

    def test_final_critic_reserve_stops_another_solver_request(self) -> None:
        base = replace(
            legacy_live_config(),
            interpretation_scout_enabled=False,
        )
        config = replace(
            base,
            max_estimated_cost_usd=(
                base.measured_critic_reserve_usd(
                    base.compact_critic_input_token_floor
                )
                + 0.001
            ),
        )
        transport = ScriptedTransport(
            [
                assistant(
                    "resp-1",
                    token_usage=usage(
                        input_tokens=0, cached_tokens=0, output_tokens=67
                    ),
                )
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(
            transport, config=config, require_intent=True
        )

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "finalization_reserve_exhausted")
        self.assertEqual(len(transport.requests), 0)
        self.assert_failed_packet(result)

    def test_fresh_accepted_critic_releases_the_reserve_for_final_call(self) -> None:
        config = replace(
            legacy_live_config(),
            interpretation_scout_enabled=False,
        )
        orchestrator, _, _ = self._make_orchestrator(
            ScriptedTransport([]), config=config, require_intent=True
        )

        with patch.object(
            orchestrator.router, "finish_requires_critic", return_value=True
        ):
            measured = orchestrator.reserve_finalization_budget()
            self.assertGreater(measured, 0.0)
            self.assertLess(measured, config.final_critic_reserve_usd())
        with patch.object(
            orchestrator.router, "finish_requires_critic", return_value=False
        ):
            self.assertEqual(orchestrator.reserve_finalization_budget(), 0.0)

    def test_stage_usage_sums_exactly_to_total_usage(self) -> None:
        transport = ScriptedTransport(
            [
                assistant(
                    "resp-1",
                    token_usage=usage(
                        input_tokens=11, cached_tokens=3, output_tokens=5
                    ),
                ),
                assistant(
                    "resp-2",
                    token_usage=usage(
                        input_tokens=13, cached_tokens=2, output_tokens=7
                    ),
                ),
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(transport)

        result = orchestrator.run()

        summed = {
            key: sum(stage[key] for stage in result.stage_usage.values())
            for key in ("input_tokens", "cached_input_tokens", "output_tokens")
        }
        self.assertEqual(summed, result.usage.to_data())
        self.assertEqual(result.stage_usage["solver"], result.usage.to_data())
        self.assertEqual(result.agent_usage["solver"], result.usage.to_data())
        self.assertEqual(
            result.agent_usage["decision_critic"], UsageTotals().to_data()
        )
        self.assertEqual(
            result.agent_usage["candidate_critic"], UsageTotals().to_data()
        )
        self.assertGreaterEqual(result.stage_metrics["render"]["count"], 1)
        self.assert_failed_packet(result)

    def test_every_terminal_class_emits_a_transparent_failed_packet(self) -> None:
        terminal_reasons = (
            "estimated_cost_budget_exhausted",
            "api_refusal",
            "api_incomplete",
            "tool_protocol_error",
            "scout_failed",
            "critic_failed",
            "worker_timeout",
            "render_failure",
            "finalization_failed",
        )
        for reason in terminal_reasons:
            with self.subTest(reason=reason):
                orchestrator, _, _ = self._make_orchestrator(
                    ScriptedTransport([])
                )
                result = orchestrator._stop(
                    reason, WorkbenchFailure(reason, "simulated failure")
                )
                self.assert_failed_packet(result)

    def test_wall_time_budget_is_checked_between_responses(self) -> None:
        now = [0.0]
        transport = ScriptedTransport(
            [assistant("resp-1")], after_call=lambda _: now.__setitem__(0, 11.0)
        )
        config = replace(
            legacy_live_config(), max_wall_time_seconds=10.0
        )
        orchestrator, _, _ = self._make_orchestrator(
            transport, config=config, clock=lambda: now[0]
        )

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "wall_time_budget_exhausted")

    def test_refusal_and_incomplete_responses_are_terminal(self) -> None:
        refusal = response(
            "resp-r",
            [
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="refusal", refusal="cannot comply")],
                )
            ],
        )
        for api_response, expected in (
            (refusal, "api_refusal"),
            (response("resp-i", [], status="incomplete"), "api_incomplete"),
        ):
            with self.subTest(expected=expected):
                orchestrator, _, _ = self._make_orchestrator(
                    ScriptedTransport([api_response])
                )
                self.assertEqual(orchestrator.run().stop_reason, expected)

    def test_repeated_tool_protocol_error_is_terminal(self) -> None:
        transport = ScriptedTransport(
            [
                function_call("resp-1", "bad-1", "unknown", "{}"),
                function_call("resp-2", "bad-2", "unknown", "{}"),
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "tool_protocol_error")
        self.assertEqual(transport.requests[1]["input"][0]["type"], "function_call_output")

    def test_missing_call_id_is_terminal_without_malformed_continuation(self) -> None:
        invalid = response(
            "resp-1",
            [
                SimpleNamespace(
                    type="function_call",
                    id="item-without-call-id",
                    call_id=None,
                    name="workbench_status",
                    arguments="{}",
                )
            ],
        )
        transport = ScriptedTransport([invalid])
        orchestrator, _, _ = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "tool_protocol_error")
        self.assertEqual(len(transport.requests), 1)

    def test_worker_timeout_and_finalization_failure_are_terminal(self) -> None:
        timeout_transport = ScriptedTransport(
            [function_call("resp-1", "call-1", "python_eval", '{"expression":"1"}')]
        )
        orchestrator, _, _ = self._make_orchestrator(timeout_transport)

        class TimeoutRouter:
            def execute(self, *args):
                raise WorkbenchFailure("worker_timeout", "worker timed out")

        orchestrator.router = TimeoutRouter()
        self.assertEqual(orchestrator.run().stop_reason, "worker_timeout")

        finish_transport = ScriptedTransport(
            [
                function_call(
                    "resp-f",
                    "call-f",
                    "finish_snapshot",
                    '{"snapshot_id":"s-999999"}',
                )
            ]
        )
        orchestrator, _, _ = self._make_orchestrator(finish_transport)
        self.assertEqual(orchestrator.run().stop_reason, "finalization_failed")

    def test_critic_snapshot_mismatch_is_returned_to_solver(self) -> None:
        transport = ScriptedTransport([assistant("unused")])
        orchestrator, _, _ = self._make_orchestrator(transport)

        stop = orchestrator._tool_failure_stop(
            "finish_snapshot",
            WorkbenchFailure(
                "critic_snapshot_mismatch",
                "The critic reviewed a different unrevised snapshot.",
            ),
        )

        self.assertIsNone(stop)

    def test_unresolved_critic_findings_are_returned_to_solver(self) -> None:
        transport = ScriptedTransport([assistant("unused")])
        orchestrator, _, _ = self._make_orchestrator(transport)

        stop = orchestrator._tool_failure_stop(
            "finish_snapshot",
            WorkbenchFailure(
                "unresolved_critic_findings",
                "The critic still has an open target finding.",
            ),
        )

        self.assertIsNone(stop)

    def test_api_exception_is_sanitized_in_the_ledger(self) -> None:
        transport = RaisingTransport(RuntimeError("Bearer sk-proj-secretvalue123"))
        orchestrator, _, ledger = self._make_orchestrator(transport)

        result = orchestrator.run()

        self.assertEqual(result.stop_reason, "api_error")
        text = ledger.events_path.read_text(encoding="utf-8")
        self.assertNotIn("secretvalue", text)
        self.assertIn("[REDACTED_OPENAI_KEY]", text)
        packet_text = Path(result.final_paths["workbench"]).read_text(
            encoding="utf-8"
        )
        self.assertNotIn("secretvalue", packet_text)
        self.assertIn("[REDACTED_OPENAI_KEY]", packet_text)


if __name__ == "__main__":
    unittest.main()
