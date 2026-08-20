from __future__ import annotations

import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench import OpenAIOrchestratorConfig, OrchestrationResult
from src.cad_workbench.openai_cli import run_one_case
from src.cad_workbench.worker import PersistentWorker
from tests.cad_workbench.test_intent import minimal_v2_ledger
from tests.cad_workbench.test_interpretation_session import scout_report


def api_response(response_id: str, call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[
            SimpleNamespace(
                type="function_call",
                id=f"item-{call_id}",
                call_id=call_id,
                name=name,
                arguments=arguments,
            )
        ],
        usage=SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=20),
            output_tokens=50,
            total_tokens=150,
        ),
        incomplete_details=None,
    )


def assistant_response(response_id: str, text: str = "Finished."):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[
            SimpleNamespace(
                type="message",
                id=f"item-{response_id}",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
        usage=SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=20),
            output_tokens=50,
            total_tokens=150,
        ),
        incomplete_details=None,
    )


class ScriptedTransport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        return next(self.responses)


class OpenAIDryRunTests(unittest.TestCase):
    def test_programmatic_default_records_the_score_first_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            start = dataset / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
            task_json = root / "task.json"
            task_json.write_text(
                json.dumps(
                    {
                        "task_id": "programmatic-default-task",
                        "request_text": "Translate the body 1 mm along X.",
                        "request_type": "edit",
                        "source_name": "box",
                        "start_step": str(start),
                        "permitted_views": [],
                    }
                ),
                encoding="utf-8",
            )
            case_root = root / "case"

            run_one_case(
                task_json,
                dataset,
                case_root,
                transport=ScriptedTransport(
                    [assistant_response("resp-1"), assistant_response("resp-2")]
                ),
                render_size=64,
            )

            config = json.loads(
                (case_root / "openai_run_manifest.json").read_text(encoding="utf-8")
            )["config"]
            self.assertEqual(
                config["architecture_profile"], "late_commitment_portfolio_v2"
            )
            self.assertEqual(config["model"], "gpt-5.6-sol")
            self.assertEqual(config["max_estimated_cost_usd"], 10.0)
            self.assertFalse(config["portfolio_expansion_enabled"])

    def test_full_fake_transport_run_materializes_auditable_packet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            start = dataset / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
            task_json = root / "task.json"
            task_json.write_text(
                json.dumps(
                    {
                        "task_id": "dry-run-task",
                        "request_text": "Translate the body 1 mm along X.",
                        "request_type": "edit",
                        "source_name": "box",
                        "start_step": str(start),
                        "permitted_views": [],
                    }
                ),
                encoding="utf-8",
            )
            candidate_source = '''\
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((1, 0, 0))
'''
            intent = minimal_v2_ledger("Translate the body 1 mm along X.")
            intent["hypotheses"][0]["prediction"] = "The body moves 1 mm along X."
            cell = (
                "import json\n"
                f"ledger = {intent!r}\n"
                "intent_path.write_text(json.dumps(ledger))\n"
                "intent.commit_draft()\n"
                f"source = {candidate_source!r}\n"
                "trial = workspace.try_code(source, label='translate-x')\n"
                "accepted = workspace.keep(trial.trial_id)"
            )
            transport = ScriptedTransport(
                [
                    assistant_response(
                        "resp-scout", json.dumps(scout_report())
                    ),
                    api_response(
                        "resp-1",
                        "call-view",
                        "python_eval",
                        '{"expression":"view.standard(\\"front\\")"}',
                    ),
                    api_response(
                        "resp-2",
                        "call-edit",
                        "python_exec",
                        json.dumps({"source": cell}),
                    ),
                    api_response(
                        "resp-3", "call-status", "workbench_status", "{}"
                    ),
                    api_response(
                        "resp-4",
                        "call-review",
                        "finish_snapshot",
                        '{"snapshot_id":"s-000001"}',
                    ),
                    api_response(
                        "resp-critic-tool",
                        "critic-call-left",
                        "critic_render",
                        '{"role":"START","view":"left"}',
                    ),
                    assistant_response(
                        "resp-critic-report",
                        json.dumps(
                            {
                                "recommendation": "finalize",
                                "summary": "No material issue found.",
                                "intent_interpretation": "Translate the only body.",
                                "target_selection": "The sole body is the target.",
                                "constraint_satisfaction": "The requested displacement is present.",
                                "functional_plausibility": "No additional behavior is material.",
                                "ambiguity_resolution": "No material alternative remains unresolved.",
                                "unrelated_geometry_preservation": "Shape is preserved.",
                                "strongest_alternative": "No materially distinct target exists.",
                                "missing_evidence": [],
                                "findings": [],
                                "finding_dispositions": [],
                                "question_dispositions": [
                                    {
                                        "question_id": question_id,
                                        "status": "CLOSED",
                                        "selected_alternative_id": f"{question_id}-a",
                                        "rejected_alternative_ids": [f"{question_id}-b"],
                                        "evidence_ids": ["s-000001"],
                                        "rationale": "The exact candidate evidence resolves this dimension.",
                                        "replacement_question_id": None,
                                    }
                                    for question_id in ("q-000000", "q-000001")
                                ],
                                "new_obligations": [],
                                "obligation_dispositions": [
                                    *[
                                        {
                                            "obligation_id": obligation_id,
                                            "status": "RESOLVED",
                                            "selected_alternative_id": None,
                                            "rejected_alternative_ids": [],
                                            "evidence_ids": ["cr-000000"],
                                            "attempted_evidence_ids": ["s-000001"],
                                            "evidence_grade": "MODEL_JUDGMENT",
                                            "limitations": [],
                                        }
                                        for obligation_id in (
                                            "contract-unparsed-000000",
                                            "contract-harness-preserve-outside-scope",
                                        )
                                    ],
                                    *[
                                        {
                                            "obligation_id": f"legacy-{question_id}",
                                            "status": "RESOLVED",
                                            "selected_alternative_id": f"{question_id}-a",
                                            "rejected_alternative_ids": [f"{question_id}-b"],
                                            "evidence_ids": ["cr-000000"],
                                            "attempted_evidence_ids": ["s-000001"],
                                            "evidence_grade": "MODEL_JUDGMENT",
                                            "limitations": [],
                                        }
                                        for question_id in ("q-000000", "q-000001")
                                    ],
                                ],
                            }
                        ),
                    ),
                    api_response(
                        "resp-5",
                        "call-finish",
                        "finish_snapshot",
                        '{"snapshot_id":"s-000001"}',
                    ),
                ]
            )
            case_root = root / "case"

            result = run_one_case(
                task_json,
                dataset,
                case_root,
                config=OpenAIOrchestratorConfig.live_one_case(
                    model="gpt-5.6-terra",
                    architecture_profile="legacy",
                ),
                transport=transport,
                render_size=64,
            )

            self.assertIsInstance(result, OrchestrationResult)
            self.assertEqual(result.stop_reason, "finalized", result.to_data())
            self.assertEqual(result.selected_snapshot_id, "s-000001")
            self.assertEqual(result.trial_count, 1)
            self.assertEqual(len(list((case_root / "snapshots").glob("s-*"))), 2)
            packet_root = Path(result.final_paths["settings"]).parent
            self.assertTrue((packet_root / "tmp.step").is_file())
            self.assertTrue((packet_root / "tmp.stl").is_file())
            self.assertTrue((packet_root / "settings.json").is_file())
            self.assertTrue((packet_root / "workbench.json").is_file())
            self.assertEqual(len(list(packet_root.glob("tmp_*.png"))), 7)
            self.assertEqual(len(transport.requests), 8)
            self.assertTrue(
                (case_root / "interpretation" / "sc-000000" / "report.json").is_file()
            )
            self.assertTrue((case_root / "critic" / "review.json").is_file())
            self.assertEqual(len(list((case_root / "atlases").glob("a-*"))), 2)
            self.assertTrue(
                (case_root / "critic" / "cr-000000" / "packet.json").is_file()
            )
            self.assertEqual(
                len(
                    list(
                        (case_root / "critic" / "cr-000000" / "interactive").glob(
                            "*/*.png"
                        )
                    )
                ),
                1,
            )
            self.assertTrue((case_root / "openai_run_manifest.json").is_file())
            self.assertTrue((case_root / "openai_events.jsonl").is_file())
            self.assertTrue((case_root / "intent" / "current.json").is_file())
            self.assertTrue(
                (
                    case_root
                    / "intent"
                    / "revisions"
                    / "i-000000"
                    / "revision.json"
                ).is_file()
            )
            self.assertTrue((case_root / "questions" / "current.json").is_file())
            self.assertEqual(
                len(list((case_root / "questions" / "revisions").glob("qrev-*"))),
                2,
            )
            self.assertTrue((case_root / "intent" / "final_decision.json").is_file())
            self.assertGreaterEqual(
                len(list((case_root / "executions").glob("x-*.json"))), 1
            )
            accepted_record = json.loads(
                (case_root / "snapshots" / "s-000001" / "record.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(accepted_record["intent_revision_id"], "i-000000")
            self.assertEqual(
                accepted_record["question_revision_id"], "qrev-000000"
            )
            self.assertEqual(
                accepted_record["intent_hypothesis_id"], "move-body"
            )
            critic_record = json.loads(
                (case_root / "critic" / "review.json").read_text(encoding="utf-8")
            )
            self.assertEqual(critic_record["evidence_id"], "cr-000000")
            self.assertEqual(critic_record["critic_packet_id"], "cp-000000")
            self.assertEqual(
                critic_record["reviewed_ledger_revision_id"], "i-000000"
            )
            self.assertEqual(critic_record["linked_ledger_revision_id"], "i-000000")
            self.assertEqual(
                critic_record["input_question_revision_id"], "qrev-000000"
            )
            self.assertEqual(
                critic_record["output_question_revision_id"], "qrev-000001"
            )
            packet = json.loads(
                (case_root / "critic" / "cr-000000" / "packet.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(packet["start_atlas_id"], "a-000000")
            self.assertEqual(packet["candidate_atlas_id"], "a-000001")
            self.assertTrue(packet["matched_framing"])
            self.assertEqual(len(packet["views"]), 7)
            self.assertIn("delta_from_start", packet["change_facts"])
            decision = json.loads(
                (case_root / "intent" / "final_decision.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(decision["selected_snapshot_id"], "s-000001")
            self.assertEqual(decision["response_kind"], "critic_agreement")
            workbench = json.loads(
                (packet_root / "workbench.json").read_text(encoding="utf-8")
            )
            self.assertEqual(workbench["selected_snapshot_id"], "s-000001")
            self.assertEqual(workbench["run_mode"], "strict")
            request_payloads = json.dumps(transport.requests).lower()
            for forbidden_target_field in (
                "target_step",
                "target_brep",
                "ground_truth_path",
                "human_solution",
            ):
                self.assertNotIn(forbidden_target_field, request_payloads)

            for path in case_root.rglob("*"):
                self.assertFalse(path.name.startswith("sk-"))
                if path.is_file() and path.suffix in {".json", ".jsonl", ".txt"}:
                    self.assertIsNone(
                        re.search(
                            r"\bsk-(?:proj-|admin-)?[A-Za-z0-9_-]{8,}\b",
                            path.read_text(encoding="utf-8"),
                        )
                    )

    def test_cleanup_error_does_not_replace_orchestration_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            start = dataset / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
            task_json = root / "task.json"
            task_json.write_text(
                json.dumps(
                    {
                        "task_id": "cleanup-task",
                        "request_text": "Inspect the body.",
                        "request_type": "edit",
                        "source_name": "box",
                        "start_step": str(start),
                        "permitted_views": [],
                    }
                ),
                encoding="utf-8",
            )
            case_root = root / "case"
            transport = ScriptedTransport(
                [assistant_response("resp-1"), assistant_response("resp-2")]
            )
            real_shutdown = PersistentWorker.shutdown

            def shutdown_then_raise(worker):
                real_shutdown(worker)
                raise RuntimeError("synthetic cleanup failure")

            with patch.object(PersistentWorker, "shutdown", shutdown_then_raise):
                result = run_one_case(
                    task_json,
                    dataset,
                    case_root,
                    config=replace(
                        OpenAIOrchestratorConfig.live_one_case(
                            model="gpt-5.6-terra",
                            architecture_profile="legacy",
                        ),
                        interpretation_scout_enabled=False,
                    ),
                    transport=transport,
                    render_size=64,
                )

            self.assertEqual(
                result.stop_reason,
                "model_stopped_without_finalizing",
                result.to_data(),
            )
            events = [
                json.loads(line)
                for line in (case_root / "openai_events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(events[-1]["kind"], "cleanup_error")
            self.assertEqual(events[-1]["resource"], "persistent_worker")
            self.assertNotIn("sk-", json.dumps(events[-1]))


if __name__ == "__main__":
    unittest.main()
