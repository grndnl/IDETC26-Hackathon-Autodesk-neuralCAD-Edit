from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.budget import BudgetGuard
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.critic_session import CriticSession
from src.cad_workbench.critic import (
    CRITIC_FORMAT,
    CRITIC_PROMPT,
    build_critic_input,
    parse_model_critic_decision,
    parse_critic_response,
)
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig, UsageTotals
from src.cad_workbench.run_ledger import RunLedger
from tests.cad_workbench.test_intent import minimal_ledger


def _usage():
    return SimpleNamespace(
        input_tokens=100,
        input_tokens_details=SimpleNamespace(cached_tokens=20),
        output_tokens=50,
        total_tokens=150,
    )


def _response(response_id: str, output: list[object], *, status: str = "completed"):
    return SimpleNamespace(
        id=response_id,
        status=status,
        output=output,
        usage=_usage(),
        incomplete_details=None,
    )


def _function_call():
    return _response(
        "critic-r1",
        [
            SimpleNamespace(
                type="function_call",
                call_id="critic-call-1",
                name="critic_render",
                arguments='{"role":"START","view":"left"}',
            )
        ],
    )


def _contract_obligation_dispositions(
    evidence_id: str,
    *,
    status: str = "RESOLVED",
) -> list[dict[str, object]]:
    evidence_ids = [evidence_id] if status != "OPEN" else []
    return [
        {
            "obligation_id": obligation_id,
            "status": status,
            "selected_alternative_id": None,
            "rejected_alternative_ids": [],
            "evidence_ids": evidence_ids,
            "attempted_evidence_ids": ["s-000001"],
            "evidence_grade": "MODEL_JUDGMENT",
            "limitations": [],
        }
        for obligation_id in (
            "contract-request-whole-000000",
            "contract-harness-preserve-outside-scope",
        )
    ]


def _report(
    *,
    evidence_id: str = "cr-000000",
    obligation_dispositions: list[dict[str, object]] | None = None,
):
    review = {
        "recommendation": "finalize",
        "summary": "The translation is consistent with the request.",
        "intent_interpretation": "Translate the only body.",
        "target_selection": "The sole solid is the target.",
        "constraint_satisfaction": "The requested displacement is present.",
        "functional_plausibility": "No additional functional behavior is material.",
        "ambiguity_resolution": "No material alternative remains unresolved.",
        "unrelated_geometry_preservation": "Shape and volume are preserved.",
        "strongest_alternative": "No materially distinct target exists.",
        "missing_evidence": [],
        "findings": [],
        "finding_dispositions": [],
        "question_dispositions": [],
        "new_obligations": [],
        "obligation_dispositions": (
            _contract_obligation_dispositions(evidence_id)
            if obligation_dispositions is None
            else obligation_dispositions
        ),
    }
    return _response(
        "critic-r2",
        [
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=json.dumps(review))],
            )
        ],
    )


def _custom_report(
    review: dict[str, object],
    response_id: str,
    *,
    evidence_id: str = "cr-000000",
):
    recommendation = str(review.get("recommendation", "finalize"))
    status = "RESOLVED" if recommendation == "finalize" else "OPEN"
    baseline = json.loads(
        _report(
            evidence_id=evidence_id,
            obligation_dispositions=_contract_obligation_dispositions(
                evidence_id, status=status
            ),
        ).output[0].content[0].text
    )
    baseline.update(review)
    if "obligation_dispositions" not in review:
        dispositions = list(baseline["obligation_dispositions"])
        if baseline.get("question_dispositions"):
            dispositions = [
                item
                for item in dispositions
                if item["obligation_id"] != "contract-request-whole-000000"
            ]
        for question in baseline.get("question_dispositions", []):
            dispositions.append(
                {
                    "obligation_id": f"legacy-{question['question_id']}",
                    "status": "RESOLVED" if question["status"] == "CLOSED" else "OPEN",
                    "selected_alternative_id": question["selected_alternative_id"],
                    "rejected_alternative_ids": question["rejected_alternative_ids"],
                    "evidence_ids": [evidence_id] if question["status"] == "CLOSED" else [],
                    "attempted_evidence_ids": question["evidence_ids"],
                    "evidence_grade": "MODEL_JUDGMENT",
                    "limitations": [],
                }
            )
        baseline["obligation_dispositions"] = dispositions
    return _response(
        response_id,
        [
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=json.dumps(baseline))],
            )
        ],
    )


def _compact_report(candidate_snapshot_id: str = "s-000001"):
    value = {
        "verdict": "finalize",
        "summary": "The candidate satisfies the literal request.",
        "findings": [],
        "decisions": [
            {
                "subject_id": obligation_id,
                "status": "resolved",
                "selected_alternative_id": None,
                "evidence_ids": [],
                "attempted_evidence_ids": [],
                "limitations": [],
                "rationale": "The exact candidate geometry supports this clause.",
            }
            for obligation_id in (
                "contract-request-whole-000000",
                "contract-harness-preserve-outside-scope",
            )
        ],
    }
    return _response(
        "critic-compact",
        [
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=json.dumps(value))],
            )
        ],
    )


def _invalid_compact_report(response_id: str):
    response = _compact_report()
    response.id = response_id
    value = json.loads(response.output[0].content[0].text)
    value["decisions"][0]["evidence_ids"] = ["missing-evidence"]
    response.output[0].content[0].text = json.dumps(value)
    return response


def _stub_critic_input(*, critic_root: Path, packet_evidence_id: str, **_kwargs):
    packet = {"evidence_id": packet_evidence_id, "views": []}
    (critic_root / "packet.json").write_text(
        json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return [{"role": "user", "content": []}], packet


class ScriptedTransport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        return next(self.responses)


class RaisingTransport:
    def create_response(self, **kwargs: object) -> object:
        raise RuntimeError("critic transport failed")


class CriticSessionTests(unittest.TestCase):
    @patch("src.cad_workbench.atlases.render_step_cameras")
    def test_universal_packet_has_matched_atlases_and_exact_change_facts(
        self, render
    ) -> None:
        def fake(step_path, outputs, **kwargs):
            paths = {}
            for name, (output_path, camera) in outputs.items():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
                paths[name] = output_path
            return paths

        render.side_effect = fake
        controller, service, candidate, config, ledger = self._fixture()
        self.addCleanup(service.close)
        critic_root = controller.store.root / "critic" / "packet-test"
        critic_root.mkdir(parents=True)

        request, packet = build_critic_input(
            task=controller.store.task,
            start=controller.snapshots[0],
            candidate=candidate,
            critic_root=critic_root,
            packet_evidence_id="cp-000000",
            atlas_store=controller.atlases,
            before_render=None,
            additional_evidence={
                "open_material_questions": [],
                "inherited_finding_state": {},
            },
        )

        self.assertEqual(packet["evidence_id"], "cp-000000")
        self.assertEqual(packet["start_atlas_id"], "a-000000")
        self.assertEqual(packet["candidate_atlas_id"], "a-000001")
        self.assertTrue(packet["matched_framing"])
        self.assertIn("delta_from_start", packet["change_facts"])
        self.assertEqual(len(packet["views"]), 7)
        content = request[0]["content"]
        self.assertEqual(
            len([item for item in content if item["type"] == "input_image"]), 2
        )
        self.assertTrue((critic_root / "packet.json").is_file())

    @patch("src.cad_workbench.atlases.render_step_cameras")
    def test_critic_packet_survives_trial_atlas_then_snapshot_promotion(
        self, render
    ) -> None:
        def fake(step_path, outputs, **kwargs):
            paths = {}
            for name, (output_path, camera) in outputs.items():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (camera.width, camera.height), "white").save(output_path)
                paths[name] = output_path
            return paths

        render.side_effect = fake
        controller, service, candidate, config, ledger = self._fixture()
        assert candidate.producer_trial_id is not None
        trial_atlas = controller.atlases.render_trial(candidate.producer_trial_id)

        result = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([_report()]),
            initial_usage=UsageTotals(),
        ).run(candidate.snapshot_id)

        packet = service.read_evidence(result.evidence_manifest["initial"]["evidence_id"])
        candidate_atlas = controller.atlases.record(packet["candidate_atlas_id"])
        self.assertEqual(trial_atlas.artifact["source_kind"], "trial")
        self.assertEqual(candidate_atlas.artifact["source_kind"], "snapshot")
        self.assertEqual(candidate_atlas.artifact["source_id"], candidate.snapshot_id)

    def test_critic_contract_rejects_missing_ambiguity_audit(self) -> None:
        response = _report()
        payload = json.loads(response.output[0].content[0].text)
        del payload["ambiguity_resolution"]
        response.output[0].content[0].text = json.dumps(payload)

        with self.assertRaisesRegex(WorkbenchFailure, "critic_invalid_response"):
            parse_critic_response(response)

    def test_critic_contract_requires_question_dispositions(self) -> None:
        response = _report()
        payload = json.loads(response.output[0].content[0].text)
        del payload["question_dispositions"]
        response.output[0].content[0].text = json.dumps(payload)

        with self.assertRaisesRegex(WorkbenchFailure, "critic_invalid_response"):
            parse_critic_response(response)

    def test_model_contract_exposes_compact_decisions_not_ledger_dispositions(
        self,
    ) -> None:
        properties = CRITIC_FORMAT["schema"]["properties"]
        statuses = properties["decisions"]["items"]["properties"]["status"]["enum"]

        self.assertEqual(statuses, ["open", "resolved", "unverified"])
        self.assertNotIn("question_dispositions", properties)
        self.assertNotIn("evidence_grade", json.dumps(CRITIC_FORMAT))
        self.assertNotIn("must be advisory, never blocking", CRITIC_PROMPT)

    def test_compact_critic_response_parser_keeps_decision_boundary(self) -> None:
        parsed = parse_model_critic_decision(_compact_report())

        self.assertEqual(parsed["verdict"], "finalize")
        self.assertNotIn("obligation_dispositions", parsed)

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_compact_decision_is_normalized_and_stored_with_legacy_review(
        self, _input
    ) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        self.addCleanup(service.close)

        result = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([_compact_report(candidate.snapshot_id)]),
            initial_usage=UsageTotals(),
        ).run(candidate.snapshot_id)

        artifact = service.read_evidence(result.evidence_id)
        self.assertEqual(artifact["model_decision"]["verdict"], "finalize")
        self.assertEqual(artifact["normalized_review"], artifact["review"])
        self.assertEqual(artifact["review"]["recommendation"], "finalize")

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_repeated_contract_error_is_bounded_and_retried_fresh(
        self, _input
    ) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        self.addCleanup(service.close)
        transport = ScriptedTransport(
            [
                _invalid_compact_report("critic-invalid-1"),
                _invalid_compact_report("critic-invalid-2"),
                _invalid_compact_report("critic-invalid-3"),
                _compact_report(candidate.snapshot_id),
            ]
        )

        with self.assertRaisesRegex(
            WorkbenchFailure, "critic_contract_correction_exhausted"
        ) as raised:
            CriticSession(
                service,
                config,
                ledger,
                transport,
                initial_usage=UsageTotals(),
            ).run(candidate.snapshot_id)

        self.assertEqual(len(transport.requests), 3)
        self.assertEqual(
            transport.requests[1]["previous_response_id"], "critic-invalid-1"
        )
        self.assertNotIn("previous_response_id", transport.requests[2])
        self.assertEqual(
            raised.exception.details["rejected_response_ids"],
            ["critic-invalid-1", "critic-invalid-2", "critic-invalid-3"],
        )
        events = [json.loads(line) for line in ledger.events_path.read_text().splitlines()]
        corrections = [
            item for item in events if item.get("kind") == "critic_contract_correction"
        ]
        self.assertEqual([item["mode"] for item in corrections], ["chained", "fresh"])

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        return_value=([{"role": "user", "content": []}], {"views": []}),
    )
    def test_missing_critic_packet_stops_before_api_call(self, _input) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        transport = ScriptedTransport([_report()])

        with self.assertRaisesRegex(WorkbenchFailure, "critic_packet_missing"):
            CriticSession(
                service,
                config,
                ledger,
                transport,
                initial_usage=UsageTotals(),
            ).run(candidate.snapshot_id)

        self.assertEqual(transport.requests, [])

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_critic_dispositions_close_factorized_material_question(self, _input) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        controller.questions.register_questions(
            "sc-test",
            [
                {
                    "dimension": "ORIENTATION",
                    "intent_strength": "STRONGLY_IMPLIED",
                    "statement": "Which axis family is intended?",
                    "alternatives": [
                        {"description": "Y", "geometric_state": "axis Y"},
                        {"description": "Z", "geometric_state": "axis Z"},
                    ],
                }
            ],
        )
        disposition = {
            "question_id": "q-000000",
            "status": "CLOSED",
            "selected_alternative_id": "q-000000-b",
            "rejected_alternative_ids": ["q-000000-a"],
            "evidence_ids": [candidate.snapshot_id],
            "rationale": "The candidate and request evidence support Z.",
            "replacement_question_id": None,
        }
        transport = ScriptedTransport(
            [
                _custom_report(
                    {"question_dispositions": [disposition]},
                    "critic-with-question",
                )
            ]
        )

        result = CriticSession(
            service,
            config,
            ledger,
            transport,
            initial_usage=UsageTotals(),
        ).run(candidate.snapshot_id)

        self.assertEqual(controller.questions.open_blocking_questions(), ())
        artifact = service.read_evidence(result.evidence_id)
        self.assertEqual(artifact["input_question_revision_id"], "qrev-000000")
        self.assertEqual(artifact["output_question_revision_id"], "qrev-000001")
        disposition_record = controller.questions.current_state()["questions"][0][
            "critic_dispositions"
        ][0]
        self.assertEqual(
            disposition_record["candidate_snapshot_id"], candidate.snapshot_id
        )

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_artifact_registration_failure_rolls_back_question_disposition(
        self, _input
    ) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        controller.questions.register_questions(
            "request-text",
            [
                {
                    "dimension": "ORIENTATION",
                    "intent_strength": "STRONGLY_IMPLIED",
                    "statement": "Which axis family is intended?",
                    "alternatives": [
                        {"description": "Y", "geometric_state": "axis Y"},
                        {"description": "Z", "geometric_state": "axis Z"},
                    ],
                }
            ],
            evidence_exists=service.evidence_exists,
        )
        disposition = {
            "question_id": "q-000000",
            "status": "CLOSED",
            "selected_alternative_id": "q-000000-b",
            "rejected_alternative_ids": ["q-000000-a"],
            "evidence_ids": [candidate.snapshot_id],
            "rationale": "Candidate evidence resolves the axis.",
            "replacement_question_id": None,
        }

        with patch.object(
            service,
            "register_critic_evidence",
            side_effect=RuntimeError("synthetic registration failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic registration failure"):
                CriticSession(
                    service,
                    config,
                    ledger,
                    ScriptedTransport(
                        [
                            _custom_report(
                                {"question_dispositions": [disposition]},
                                "critic-transaction-failure",
                            )
                        ]
                    ),
                    initial_usage=UsageTotals(),
                ).run(candidate.snapshot_id)

        self.assertEqual(
            controller.questions.open_blocking_questions()[0]["status"], "OPEN"
        )
        self.assertFalse(
            (controller.store.root / "critic" / "cr-000000" / "review.json").exists()
        )

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_later_critic_inherits_and_closes_prior_blocker(self, _input) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        blocker = {
            "severity": "high",
            "category": "target",
            "description": "The selected surface may belong to the wrong component.",
            "suggested_check": "Compare component bounds.",
            "blocking": True,
            "intent_strength": "STRONGLY_IMPLIED",
            "claim_requiring_resolution": "The selected component is the requested one.",
            "unresolved_alternatives": ["component A", "component B"],
            "required_resolution": "Provide discriminating geometric evidence.",
            "supporting_evidence": [candidate.snapshot_id],
        }
        first = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport(
                [
                    _custom_report(
                        {"recommendation": "revise", "findings": [blocker]},
                        "critic-first",
                    )
                ]
            ),
            initial_usage=UsageTotals(),
        ).run(candidate.snapshot_id)
        disposition = {
            "finding_id": "cr-000000-f-000",
            "status": "CLOSED",
            "rationale": "The measured component bounds resolve the referent.",
            "evidence": [candidate.snapshot_id],
            "replacement_finding_id": None,
        }
        second = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport(
                [
                    _custom_report(
                        {
                            "recommendation": "finalize",
                            "finding_dispositions": [disposition],
                            "obligation_dispositions": [
                                *_contract_obligation_dispositions("cr-000001"),
                                {
                                    "obligation_id": "legacy-cr-000000-f-000",
                                    "status": "RESOLVED",
                                    "selected_alternative_id": None,
                                    "rejected_alternative_ids": [
                                        "component A",
                                        "component B",
                                    ],
                                    "evidence_ids": ["cr-000001"],
                                    "attempted_evidence_ids": [candidate.snapshot_id],
                                    "evidence_grade": "MODEL_JUDGMENT",
                                    "limitations": [],
                                },
                            ],
                        },
                        "critic-second",
                        evidence_id="cr-000001",
                    )
                ]
            ),
            initial_usage=first.usage,
        ).run(candidate.snapshot_id)

        first_artifact = service.read_evidence(first.evidence_id)
        second_artifact = service.read_evidence(second.evidence_id)
        self.assertEqual(
            first_artifact["finding_state"]["open_blocking_findings"][0]["finding_id"],
            "cr-000000-f-000",
        )
        self.assertEqual(
            second_artifact["inherited_finding_state"], first_artifact["finding_state"]
        )
        self.assertEqual(second_artifact["finding_state"]["open_blocking_findings"], [])

    def _fixture(self, *, guard: BudgetGuard | None = None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        step = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
        task = TaskSpec("critic-session", "Translate the box.", "edit", "box", step)
        controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        service = WorkbenchService(
            controller, viewport_size=(64, 64), budget_guard=guard
        )
        self.addCleanup(service.close)
        controller.intent.current_path.write_text(
            json.dumps(minimal_ledger()), encoding="utf-8"
        )
        controller.intent.capture(evidence_exists=service.evidence_exists)
        trial = controller.try_action("translate", vector=(1, 0, 0))
        candidate = controller.keep(
            trial.trial_id, intent_link=controller.intent.require_promotable()
        )
        config = OpenAIOrchestratorConfig.live_one_case()
        ledger = RunLedger.initialize(
            controller.store.root, task_id=task.task_id, config=config
        )
        return controller, service, candidate, config, ledger

    @staticmethod
    def _assert_not_finalized(controller: WorkbenchController) -> None:
        assert list((controller.store.root / "final").iterdir()) == []
        assert not controller.intent.final_decision_path.exists()

    def test_fresh_interactive_session_chains_only_critic_responses(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(step))
            task = TaskSpec("critic-session", "Translate the box.", "edit", "box", step)
            controller = WorkbenchController.start(
                task,
                root / "case",
                python_executable=Path(__import__("sys").executable),
                render_size=(64, 64),
            )
            service = WorkbenchService(controller, viewport_size=(64, 64))
            self.addCleanup(service.close)
            controller.intent.current_path.write_text(
                json.dumps(minimal_ledger()), encoding="utf-8"
            )
            controller.intent.capture(evidence_exists=service.evidence_exists)
            trial = controller.try_action("translate", vector=(1, 0, 0))
            candidate = controller.keep(
                trial.trial_id, intent_link=controller.intent.require_promotable()
            )
            revised_ledger = minimal_ledger()
            revised_ledger["hypotheses"][0]["rationale"] = (
                "A later interpretation retained for critic history."
            )
            controller.intent.current_path.write_text(
                json.dumps(revised_ledger), encoding="utf-8"
            )
            controller.intent.capture(evidence_exists=service.evidence_exists)
            config = OpenAIOrchestratorConfig.live_one_case()
            ledger = RunLedger.initialize(
                controller.store.root, task_id=task.task_id, config=config
            )
            transport = ScriptedTransport([_function_call(), _report()])
            session = CriticSession(
                service,
                config,
                ledger,
                transport,
                initial_usage=UsageTotals(input_tokens=10, output_tokens=5),
            )

            result = session.run(candidate.snapshot_id)

            self.assertEqual(result.evidence_id, "cr-000000")
            self.assertEqual(result.review["recommendation"], "finalize")
            self.assertEqual(result.response_ids, ("critic-r1", "critic-r2"))
            self.assertEqual(result.tool_call_count, 1)
            self.assertEqual(result.usage.input_tokens, 200)
            self.assertEqual(result.usage.cached_input_tokens, 40)
            self.assertEqual(result.usage.output_tokens, 100)
            first, second = transport.requests
            self.assertEqual(
                [request["max_output_tokens"] for request in transport.requests],
                [16384, 16384],
            )
            self.assertNotIn("previous_response_id", first)
            self.assertEqual(second["previous_response_id"], "critic-r1")
            self.assertNotIn("crv-000000", json.dumps(first["input"]))
            first_packet = json.loads(first["input"][0]["content"][0]["text"])
            self.assertEqual(first_packet["evidence_id"], "cp-000000")
            self.assertEqual(first_packet["start_atlas_id"], "a-000000")
            self.assertEqual(first_packet["candidate_atlas_id"], "a-000001")
            self.assertTrue(first_packet["matched_framing"])
            self.assertEqual(
                first_packet["available_start_evidence_ids"]["xcaf_metadata"],
                "xcaf-start",
            )
            self.assertEqual(
                service.read_evidence("cp-000000")["candidate_snapshot_id"],
                candidate.snapshot_id,
            )
            history = first_packet["ledger_revision_history"]
            self.assertEqual(
                [item["revision_id"] for item in history],
                ["i-000000", "i-000001"],
            )
            self.assertIn("crv-000000", json.dumps(second["input"]))
            self.assertTrue(
                any(
                    part.get("type") == "input_image"
                    for item in second["input"]
                    if item.get("role") == "user"
                    for part in item["content"]
                )
            )
            solver_tools = {"python_exec", "python_eval", "workbench_status", "finish_snapshot"}
            for request in transport.requests:
                self.assertTrue(
                    {tool["name"] for tool in request["tools"]}.isdisjoint(solver_tools)
                )
            artifact = json.loads(
                (controller.store.root / "critic" / "cr-000000" / "review.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(artifact["evidence_id"], "cr-000000")
            self.assertEqual(artifact["critic_packet_id"], "cp-000000")
            self.assertEqual(artifact["reviewed_ledger_revision_id"], "i-000001")
            (controller.store.root / "critic" / "cr-000000" / "review.json").write_text(
                "{}\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                WorkbenchFailure, "evidence_integrity_error"
            ):
                service.read_evidence("cr-000000")

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_multiple_sessions_allocate_distinct_immutable_evidence(self, _input) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        first = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([_report()]),
            initial_usage=UsageTotals(),
        ).run(candidate.snapshot_id)
        second = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport(
                [_report(evidence_id="cr-000001", obligation_dispositions=[])]
            ),
            initial_usage=first.usage,
        ).run(candidate.snapshot_id)

        self.assertEqual((first.evidence_id, second.evidence_id), (
            "cr-000000", "cr-000001"
        ))
        self.assertNotEqual(first.artifact_path, second.artifact_path)
        self.assertTrue(first.artifact_path.is_file())
        self.assertTrue(second.artifact_path.is_file())
        self.assertEqual(
            service.latest_critic_evidence(
                candidate.snapshot_id, candidate.intent_revision_id
            )["evidence_id"],
            "cr-000001",
        )

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_invalid_entity_handle_is_recoverable_critic_evidence(self, _input) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        invalid_measurement = _response(
            "critic-invalid-handle",
            [
                SimpleNamespace(
                    type="function_call",
                    call_id="critic-measure-invalid",
                    name="critic_measure_entities",
                    arguments=json.dumps(
                        {
                            "role": "CANDIDATE",
                            "handles": [
                                {
                                    "snapshot_id": candidate.snapshot_id,
                                    "entity_kind": "body",
                                    "entity_index": 0,
                                    "fingerprint": "unknown",
                                }
                            ],
                        }
                    ),
                )
            ],
        )
        transport = ScriptedTransport([invalid_measurement, _report()])

        try:
            result = CriticSession(
                service,
                config,
                ledger,
                transport,
                initial_usage=UsageTotals(),
            ).run(candidate.snapshot_id)
        except WorkbenchFailure as error:
            self.fail(f"critic selection error escaped the tool result: {error}")

        self.assertEqual(result.review["recommendation"], "finalize")
        tool_output = json.loads(transport.requests[1]["input"][0]["output"])
        self.assertFalse(tool_output["ok"])
        self.assertEqual(tool_output["error"]["code"], "invalid_selection")

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_terminal_failure_paths_do_not_finalize(self, _build_input) -> None:
        refusal = _response(
            "critic-refusal",
            [
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="refusal", refusal="no")],
                )
            ],
        )
        malformed = _response(
            "critic-malformed",
            [
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="{}")],
                )
            ],
        )
        incomplete = _response("critic-incomplete", [], status="incomplete")
        tool_failure = _response(
            "critic-tool-failure",
            [
                SimpleNamespace(
                    type="function_call",
                    call_id="critic-bad-call",
                    name="solver_tool",
                    arguments="{}",
                )
            ],
        )
        cases = (
            ("critic_refusal", ScriptedTransport([refusal])),
            ("critic_invalid_response", ScriptedTransport([malformed])),
            ("critic_api_incomplete", ScriptedTransport([incomplete])),
            ("critic_api_error", RaisingTransport()),
            ("critic_tool_protocol_error", ScriptedTransport([tool_failure])),
        )
        for expected, transport in cases:
            with self.subTest(expected=expected):
                controller, service, candidate, config, ledger = self._fixture()
                session = CriticSession(
                    service,
                    config,
                    ledger,
                    transport,
                    initial_usage=UsageTotals(),
                )
                with self.assertRaisesRegex(WorkbenchFailure, expected):
                    session.run(candidate.snapshot_id)
                self._assert_not_finalized(controller)

    def test_render_failure_does_not_finalize(self) -> None:
        controller, service, candidate, config, ledger = self._fixture()
        session = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([]),
            initial_usage=UsageTotals(),
        )
        with patch(
            "src.cad_workbench.critic_session.build_critic_input",
            side_effect=WorkbenchFailure(
                "critic_render_failure", "simulated renderer failure"
            ),
        ):
            with self.assertRaisesRegex(WorkbenchFailure, "critic_render_failure"):
                session.run(candidate.snapshot_id)
        self._assert_not_finalized(controller)

    @patch(
        "src.cad_workbench.critic_session.build_critic_input",
        side_effect=_stub_critic_input,
    )
    def test_wall_time_and_cost_exhaustion_do_not_finalize(self, _build_input) -> None:
        now = [0.0]
        guard = BudgetGuard(
            max_trials=None,
            max_renders=None,
            max_wall_time_seconds=1.0,
            clock=lambda: now[0],
        )
        controller, service, candidate, config, ledger = self._fixture(guard=guard)
        now[0] = 2.0
        session = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([]),
            initial_usage=UsageTotals(),
        )
        with self.assertRaisesRegex(WorkbenchFailure, "wall_time_budget_exhausted"):
            session.run(candidate.snapshot_id)
        self._assert_not_finalized(controller)

        controller, service, candidate, config, ledger = self._fixture()
        config = replace(config, max_estimated_cost_usd=0.000001)
        session = CriticSession(
            service,
            config,
            ledger,
            ScriptedTransport([]),
            initial_usage=UsageTotals(input_tokens=1_000_000),
        )
        with self.assertRaisesRegex(
            WorkbenchFailure, "estimated_cost_budget_exhausted"
        ):
            session.run(candidate.snapshot_id)
        self._assert_not_finalized(controller)


if __name__ == "__main__":
    unittest.main()
