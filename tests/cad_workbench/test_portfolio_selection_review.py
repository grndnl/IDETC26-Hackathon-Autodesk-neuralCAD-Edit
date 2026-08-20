from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.late_commitment_contracts import canonical_digest
from src.cad_workbench.late_commitment_store import LateCommitmentArtifactStore
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.portfolio_selection_review import (
    PortfolioSelectionReviewSession,
    SELECTION_REVIEW_FORMAT,
    SELECTION_REVIEW_PROMPT,
    validate_selection_payload,
)
from src.cad_workbench.run_ledger import RunLedger
from tests.cad_workbench.render_fakes import install_fast_rendering


def _response(response_id: str, payload: dict[str, object]):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=json.dumps(payload),
        output=[],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=30,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _tool_response(response_id: str):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="list-a",
                name="critic_list_entities",
                arguments=json.dumps(
                    {"role": "A", "kind": "body", "offset": 0, "limit": 1}
                ),
            )
        ],
        usage=SimpleNamespace(
            input_tokens=50,
            output_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _python_tool_response(response_id: str, call_id: str):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id=call_id,
                name="critic_python_eval",
                arguments=json.dumps({"expression": "models['SLOT_A'].Volume()"}),
            )
        ],
        usage=SimpleNamespace(
            input_tokens=50,
            output_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
    )


def _selection(slot: str = "A") -> dict[str, object]:
    return {
        "disposition": "SELECT",
        "summary": "This slot best matches the requested placement and extent.",
        "request_reading": "Add the feature to the specified side.",
        "uncertainty_dimensions": ["side"],
        "strongest_missing_interpretation": None,
        "strongest_missing_interpretation_material": False,
        "selected_slot": slot,
        "required_alternative": None,
        "blocking_issues": [],
    }


class _Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create_response(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


class PortfolioSelectionReviewTests(unittest.TestCase):
    def test_prompt_keeps_expansion_advisory_and_case_neutral(self) -> None:
        self.assertNotIn("operation_basis", SELECTION_REVIEW_PROMPT)
        self.assertIn("must use PORTFOLIO_INCOMPLETE", SELECTION_REVIEW_PROMPT)
        self.assertNotIn("raised relief", SELECTION_REVIEW_PROMPT)
        self.assertNotIn("recessed or cut", SELECTION_REVIEW_PROMPT)
        self.assertNotIn("surface pattern", SELECTION_REVIEW_PROMPT)

    def setUp(self) -> None:
        install_fast_rendering(self)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        start = root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec(
            "portfolio-task",
            "Add a 2 mm boss to the left side.",
            "edit",
            "box.step",
            start,
        )
        self.controller = WorkbenchController.start(
            task,
            root / "case",
            python_executable=Path(__import__("sys").executable),
            render_size=(64, 64),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(64, 64))
        self.addCleanup(self.service.close)
        self.positive = self.controller.try_action("translate", vector=(2, 0, 0))
        self.negative = self.controller.try_action("translate", vector=(-2, 0, 0))
        self.store = LateCommitmentArtifactStore(self.controller.store.root)
        facts = self.store.create_request_facts(
            {
                "request_id": task.task_id,
                "request_sha256": __import__("hashlib").sha256(
                    task.request_text.encode()
                ).hexdigest(),
                "literal_clauses": [task.request_text],
                "dimensions": [
                    {
                        "name": "boss_size",
                        "value": 2.0,
                        "unit": "mm",
                        "clause": task.request_text,
                    }
                ],
                "feature_counts": [1],
                "preservation_clauses": [],
                "named_operations": ["add boss"],
                "explicit_relationships": ["left side"],
                "unresolved_wording": [],
            }
        )
        self.facts = facts
        facts_sha = canonical_digest(facts.to_data())
        hypotheses = []
        for side in ("positive X side", "negative X side"):
            hypotheses.append(
                self.store.create_hypothesis(
                    {
                        "request_facts_id": facts.facts_id,
                        "request_facts_sha256": facts_sha,
                        "interpretation": f"Place the boss on the {side}.",
                        "semantic_signature": {
                            "target": side,
                            "operation": "ADD",
                            "placement": side,
                            "orientation": "normal to side",
                            "extent": "one local boss",
                            "count": 1,
                        },
                        "confidence": "MEDIUM",
                        "decision_materiality": "GEOMETRY_CHANGING",
                        "evidence_ids": [],
                        "contrasts": [],
                    }
                )
            )
        entries = []
        for hypothesis, trial in zip(
            hypotheses, (self.positive, self.negative), strict=True
        ):
            entries.append(
                {
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "trial_id": trial.trial_id,
                    "candidate_sha256": trial.candidate_sha256,
                    "validation_sha256": canonical_digest(trial.validation.to_data()),
                    "receipt_binding_id": None,
                    "evidence_ids": [],
                }
            )
        self.portfolio = self.store.create_portfolio(
            entries,
            facts.facts_id,
            base_snapshot_id="s-000000",
            preferred_trial_id=self.positive.trial_id,
        )
        self.config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.ledger = RunLedger.initialize(
            self.controller.store.root, task_id=task.task_id, config=self.config
        )

    def session(self, responses):
        transport = _Transport(responses)

        def reverse(values):
            values.reverse()

        session = PortfolioSelectionReviewSession(
            self.service,
            self.store,
            self.config,
            self.ledger,
            transport,
            shuffle=reverse,
        )
        return session, transport

    def test_packet_is_anonymous_randomized_and_hash_bound(self) -> None:
        session, transport = self.session([_response("r-select", _selection("A"))])

        result = session.run(self.portfolio.portfolio_id)

        self.assertEqual(result.protocol.status, "VALIDATED")
        self.assertEqual(result.slot_mapping["A"], self.negative.trial_id)
        self.assertEqual(result.selected.trial_id, self.negative.trial_id)
        self.assertEqual(
            result.review.portfolio_sha256,
            canonical_digest(self.portfolio.to_data()),
        )
        self.assertEqual(
            result.selected.candidate_sha256, self.negative.candidate_sha256
        )
        serialized = json.dumps(transport.requests[0]["input"])
        for forbidden in (
            self.positive.trial_id,
            self.negative.trial_id,
            "h-000000",
            "h-000001",
            "engineer_preferred_trial_id",
            "expansion_of",
            "positive-x",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertIn(self.positive.candidate_sha256, serialized)
        self.assertIn(self.negative.candidate_sha256, serialized)
        self.assertIn("Anonymous matched CAD atlas", serialized)
        self.assertIn("Anonymous same-camera CAD comparison", serialized)

    def test_invalid_model_authored_ids_get_one_closed_schema_correction(self) -> None:
        invalid = {**_selection(), "review_id": "model-owned"}
        session, _ = self.session(
            [_response("r-invalid", invalid), _response("r-valid", _selection("B"))]
        )

        result = session.run(self.portfolio.portfolio_id)

        self.assertEqual(result.protocol.status, "VALIDATED")
        self.assertEqual(result.protocol.correction_count, 1)
        self.assertEqual(result.selected.trial_id, self.positive.trial_id)

    def test_tool_outputs_preserve_anonymous_slot_handles(self) -> None:
        session, transport = self.session(
            [_tool_response("r-tool"), _response("r-select", _selection("A"))]
        )

        result = session.run(self.portfolio.portfolio_id)

        self.assertEqual(result.protocol.status, "VALIDATED")
        tool_followup = json.dumps(transport.requests[1]["input"])
        self.assertIn("slot:A", tool_followup)
        self.assertNotIn(self.positive.trial_id, tool_followup)
        self.assertNotIn(self.negative.trial_id, tool_followup)

    def test_repeated_fresh_selections_have_independent_python_namespaces(self) -> None:
        first, _ = self.session(
            [
                _python_tool_response("r-python-1", "call-python-1"),
                _response("r-select-1", _selection("A")),
            ]
        )
        second, _ = self.session(
            [
                _python_tool_response("r-python-2", "call-python-2"),
                _response("r-select-2", _selection("A")),
            ]
        )

        self.assertEqual(
            first.run(self.portfolio.portfolio_id).protocol.status, "VALIDATED"
        )
        self.assertEqual(
            second.run(self.portfolio.portfolio_id).protocol.status, "VALIDATED"
        )
        python_cells = sorted(
            self.controller.store.root.glob(
                "critic/portfolio_selection/session-*/python/pcell-000000.json"
            )
        )
        self.assertEqual(len(python_cells), 2)

    def test_closed_schema_disposition_invariants(self) -> None:
        incomplete = {
            **_selection(),
            "disposition": "PORTFOLIO_INCOMPLETE",
            "strongest_missing_interpretation": (
                "Use the opposite face with the same extent."
            ),
            "strongest_missing_interpretation_material": True,
            "selected_slot": None,
            "required_alternative": "Try the opposite face with the same extent.",
        }
        rejected = {
            **_selection(),
            "disposition": "REJECT_ALL",
            "selected_slot": None,
            "blocking_issues": ["Neither candidate adds a boss."],
        }
        self.assertEqual(
            validate_selection_payload(
                incomplete,
                available_slots={"A", "B"},
                expansion_available=True,
            )[
                "disposition"
            ],
            "PORTFOLIO_INCOMPLETE",
        )
        with self.assertRaisesRegex(ValueError, "does not permit REJECT_ALL"):
            validate_selection_payload(
                rejected,
                available_slots={"A", "B"},
                expansion_available=True,
            )
        with self.assertRaisesRegex(ValueError, "expansion budget is exhausted"):
            validate_selection_payload(
                incomplete,
                available_slots={"A", "B"},
                expansion_available=False,
            )
        with self.assertRaisesRegex(ValueError, "selected slot"):
            validate_selection_payload(
                _selection("C"),
                available_slots={"A", "B"},
                expansion_available=True,
            )

        material_missing = {
            **_selection(),
            "strongest_missing_interpretation": (
                "Use a materially different operation class on the same target."
            ),
            "strongest_missing_interpretation_material": True,
        }
        with self.assertRaisesRegex(ValueError, "must consume portfolio expansion"):
            validate_selection_payload(
                material_missing,
                available_slots={"A", "B"},
                expansion_available=True,
            )
        self.assertEqual(
            validate_selection_payload(
                material_missing,
                available_slots={"A", "B"},
                expansion_available=False,
            )["disposition"],
            "SELECT",
        )

        nonmaterial_missing = {
            **_selection(),
            "strongest_missing_interpretation": (
                "Use 2.05 mm instead of the inferred 2.00 mm spacing."
            ),
            "strongest_missing_interpretation_material": False,
        }
        self.assertEqual(
            validate_selection_payload(
                nonmaterial_missing,
                available_slots={"A", "B"},
                expansion_available=True,
            )["disposition"],
            "SELECT",
        )

        disposition_schema = SELECTION_REVIEW_FORMAT["schema"]["properties"][
            "disposition"
        ]
        self.assertEqual(
            disposition_schema["enum"], ["SELECT", "PORTFOLIO_INCOMPLETE"]
        )


if __name__ == "__main__":
    unittest.main()
