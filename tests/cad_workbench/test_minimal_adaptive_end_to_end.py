from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.openai_cli import run_one_case
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from tests.cad_workbench.render_fakes import install_fast_rendering


def _usage() -> object:
    return SimpleNamespace(
        input_tokens=100,
        input_tokens_details=SimpleNamespace(cached_tokens=20),
        output_tokens=50,
        total_tokens=150,
    )


def _call(response_id: str, call_id: str, name: str, arguments: object) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[
            SimpleNamespace(
                type="function_call",
                id=f"item-{call_id}",
                call_id=call_id,
                name=name,
                arguments=(
                    arguments if isinstance(arguments, str) else json.dumps(arguments)
                ),
            )
        ],
        usage=_usage(),
        incomplete_details=None,
    )


def _message(response_id: str, payload: dict[str, object]) -> object:
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output=[
            SimpleNamespace(
                type="message",
                id=f"item-{response_id}",
                role="assistant",
                content=[
                    SimpleNamespace(type="output_text", text=json.dumps(payload))
                ],
            )
        ],
        usage=_usage(),
        incomplete_details=None,
    )


class _Transport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []

    def create_response(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        return next(self.responses)


class MinimalAdaptiveEndToEndTests(unittest.TestCase):
    def test_literal_run_preserves_packet_contract_without_legacy_model_protocol(self) -> None:
        install_fast_rendering(self)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            dataset = root / "dataset"
            dataset.mkdir()
            start = dataset / "start.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
            task_path = root / "task.json"
            task_path.write_text(
                json.dumps(
                    {
                        "task_id": "minimal-e2e",
                        "request_text": "Translate the body 1 mm along X.",
                        "request_type": "edit",
                        "source_name": "box",
                        "start_step": str(start),
                        "permitted_views": [],
                    }
                ),
                encoding="utf-8",
            )
            decision = {
                "target": "the sole body",
                "operation": "translate",
                "parameters": ["distance=1 mm", "axis=+X"],
                "placement": "1 mm along +X",
                "orientation": None,
                "extent": "whole body",
                "feature_count": None,
                "preservation": ["preserve shape and topology"],
                "material_choices": [],
                "evidence_ids": ["s-000000"],
                "limitations": [],
            }
            candidate_source = '''\
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((1, 0, 0))
'''
            source = (
                f"source = {candidate_source!r}\n"
                "trial = workspace.try_code(source, label='translate-x')\n"
                "accepted = workspace.keep(trial.trial_id)"
            )
            critic = {
                "verdict": "FINALIZE",
                "summary": "The exact candidate matches the literal translation.",
                "operation_receipt_conversion": "NOT_APPLICABLE",
                "issues": [],
                "checks": {
                    "explicit_dimensions": "PASS",
                    "feature_count": "NOT_APPLICABLE",
                    "preservation": "PASS",
                    "structural_validity": "PASS",
                },
            }
            transport = _Transport(
                [
                    _call("solver-1", "decision", "record_edit_decision", decision),
                    _call("solver-2", "edit", "python_exec", {"source": source}),
                    _call(
                        "solver-3",
                        "review",
                        "finish_snapshot",
                        {"snapshot_id": "s-000001"},
                    ),
                    _message("critic-1", critic),
                ]
            )
            case_root = root / "case"

            result = run_one_case(
                task_path,
                dataset,
                case_root,
                config=OpenAIOrchestratorConfig.live_one_case(
                    architecture_profile="minimal_adaptive"
                ),
                transport=transport,
                render_size=64,
            )

            self.assertTrue(result.success, result.to_data())
            self.assertEqual(len(transport.requests), 4)
            packet = Path(result.final_paths["settings"]).parent
            self.assertTrue((packet / "tmp.step").is_file())
            self.assertTrue((packet / "tmp.stl").is_file())
            self.assertEqual(len(list(packet.glob("tmp_*.png"))), 7)
            settings = json.loads((packet / "settings.json").read_text())
            self.assertEqual(settings["semantic_outcome"], "VERIFIED")
            manifest = json.loads(
                (case_root / "openai_run_manifest.json").read_text()
            )
            self.assertEqual(
                manifest["config"]["architecture_profile"], "minimal_adaptive"
            )
            self.assertEqual(manifest["manifest_version"], 2)
            self.assertTrue(
                (case_root / "decisions/revisions/d-000000/decision.json").is_file()
            )
            self.assertTrue(
                (case_root / "decisions/revisions/d-000001/decision.json").is_file()
            )
            self.assertTrue((case_root / "critic/cr-000000/review.json").is_file())
            self.assertFalse((case_root / "intent/current.json").exists())
            first_request = transport.requests[0]
            self.assertIn("record_edit_decision", {
                tool["name"] for tool in first_request["tools"]
            })
            self.assertNotIn("intent.commit_draft", first_request["instructions"])


if __name__ == "__main__":
    unittest.main()
