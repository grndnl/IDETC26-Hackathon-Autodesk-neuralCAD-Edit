"""Milestone 11A tests through the public :class:`Harness` interface."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    InteractionPolicy,
    PlannerMetadata,
)


class StaticPlanner:
    name = "milestone11a-static-planner"
    metadata = PlannerMetadata(model="milestone11a-static")

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def propose(self, task, snapshot, feedback):
        return self.payload


def _selector(kind: str, rank_by: str) -> dict[str, Any]:
    return {"kind": kind, "scope": "single", "rank_by": rank_by}


def _obligation(
    obligation_id: str,
    requirement: str,
    *,
    status: str = "planned",
    blocker: str | None = None,
    clarification_question: str | None = None,
) -> dict[str, Any]:
    return {
        "obligation_id": obligation_id,
        "requirement": requirement,
        "status": status,
        "blocker": blocker,
        "clarification_question": clarification_question,
    }


def _draft(
    steps: list[dict[str, Any]],
    obligations: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "task_summary": "Perform every explicit request clause.",
        "obligations": obligations,
        "steps": steps,
        "constraints": ["Preserve unrelated geometry."],
        "success_criteria": ["Every obligation is accounted for."],
        "assumptions": [],
        "uncertainties": [],
    }


def _step(
    step_id: str,
    operation: str,
    parameters: dict[str, Any],
    obligation_ids: list[str],
    *,
    selector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "step_id": step_id,
        "operation": operation,
        "target_description": "Deterministic synthetic target.",
        "parameters": parameters,
        "obligation_ids": obligation_ids,
        "rationale": "Exercise one public harness path.",
    }
    if selector is not None:
        payload["target_selector"] = selector
    return payload


class Milestone11ATests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-m11a-")
        self.root = Path(self.temp.name)
        self.source = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.source))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_payload(
        self,
        label: str,
        payload: dict[str, Any],
        *,
        source: Path | None = None,
        execute: bool = True,
        metadata: dict[str, Any] | None = None,
        interaction_policy: InteractionPolicy | None = None,
    ):
        task = EditTask(
            request_id=label,
            instruction="Perform both requested changes.",
            step_path=source or self.source,
            metadata={"require_obligation_ledger": True, **(metadata or {})},
        )
        return Harness(
            planner=StaticPlanner(payload),
            execute=execute,
            interaction_policy=interaction_policy,
        ).run(
            task,
            self.root / label,
        )

    def test_uncovered_obligation_stops_before_execution(self) -> None:
        payload = _draft(
            [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [2.0, 0.0, 0.0]},
                    ["O1"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [
                _obligation("O1", "Move the part."),
                _obligation("O2", "Add the requested hole."),
            ],
        )

        result = self.run_payload("uncovered", payload)

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "obligation")
        self.assertEqual(result.attempts[0].terminal_stage, "obligation")
        self.assertEqual(result.attempts[0].issues[0].code, "uncovered_obligation")
        self.assertIsNone(result.execution)
        self.assertFalse((self.root / "uncovered/candidate.step").exists())

    def test_blocked_obligation_requests_clarification(self) -> None:
        payload = _draft(
            [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [2.0, 0.0, 0.0]},
                    ["O1"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [
                _obligation("O1", "Move the part."),
                _obligation(
                    "O2",
                    "Place the new hole.",
                    status="blocked",
                    blocker="No hole location is given.",
                    clarification_question="Where should the new hole be centered?",
                ),
            ],
        )

        result = self.run_payload(
            "blocked",
            payload,
            interaction_policy=InteractionPolicy(enabled=True),
        )

        self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
        self.assertEqual(result.failure_stage, "obligation")
        self.assertEqual(
            result.clarification_questions,
            ("Where should the new hole be centered?",),
        )
        self.assertIsNone(result.execution)

    def test_blocked_obligation_is_feedback_when_interaction_is_off(self) -> None:
        blocked = _draft(
            [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [2.0, 0.0, 0.0]},
                    ["O1"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [
                _obligation("O1", "Move the part."),
                _obligation(
                    "O2",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where should the new hole be centered?",
                ),
            ],
        )
        resolved = _draft(
            [
                _step(
                    "move",
                    "translate",
                    {"translation_xyz_mm": [2.0, 0.0, 0.0]},
                    ["O1", "O2"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [
                _obligation("O1", "Move the part."),
                _obligation("O2", "Use the smallest source-feasible placement."),
            ],
        )

        class _ResolveAfterFeedback:
            name = "resolve-blocked-after-feedback"
            metadata = PlannerMetadata(model="deterministic-blocked-repair")

            def propose(self, task, snapshot, feedback):
                return resolved if feedback else blocked

        task = EditTask(
            request_id="blocked-autonomous",
            instruction="Perform both requested changes.",
            step_path=self.source,
            metadata={"require_obligation_ledger": True},
        )
        result = Harness(planner=_ResolveAfterFeedback(), execute=False).run(
            task,
            self.root / "blocked-autonomous",
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "autonomous")
        self.assertEqual(result.attempts[0].issues[0].code, "blocked_obligation")

    def test_signed_distance_alias_is_canonicalized_before_execution(self) -> None:
        payload = _draft(
            [
                _step(
                    "extend",
                    "offset_face",
                    {"signed distance_mm": 2.0},
                    ["O1"],
                    selector=_selector("face", "max_z"),
                )
            ],
            [_obligation("O1", "Extend the selected end face by 2 mm.")],
        )

        result = self.run_payload("distance-alias", payload)

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        assert result.execution is not None
        self.assertEqual(result.plan.steps[0].parameters, {"distance_mm": 2.0})
        self.assertEqual(
            result.execution.steps[0].requested_parameters,
            {"distance_mm": 2.0},
        )

    def test_nested_tool_primitive_is_normalized_before_boolean_cut(self) -> None:
        payload = _draft(
            [
                _step(
                    "cut",
                    "boolean_cut",
                    {
                        "tool_primitive": {
                            "kind": "cylinder",
                            "dimensions": {"diameter_mm": 4.0, "length_mm": 40.0},
                            "placement": {
                                "center_xyz_mm": [0.0, 0.0, 0.0],
                                "axis_direction_xyz": [0.0, 0.0, 1.0],
                            },
                        }
                    },
                    ["O1"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [_obligation("O1", "Cut one 4 mm through hole.")],
        )

        result = self.run_payload("tool-normalization", payload)

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.plan is not None
        tool = result.plan.steps[0].parameters["tool"]
        self.assertEqual(tool["radius_mm"], 2.0)
        self.assertEqual(tool["height_mm"], 40.0)
        self.assertEqual(tool["axis_xyz"], [0.0, 0.0, 1.0])
        self.assertEqual(tool["start_xyz_mm"], [0.0, 0.0, -20.0])

    def test_named_axis_inside_primitive_placement_is_normalized(self) -> None:
        payload = _draft(
            [
                _step(
                    "cut-y",
                    "boolean_cut",
                    {
                        "tool_primitive": {
                            "kind": "cylinder",
                            "dimensions": {"diameter_mm": 2.0, "height_mm": 20.0},
                            "placement": {
                                "center_xyz_mm": [0.0, 0.0, 0.0],
                                "axis": "global_y",
                            },
                        }
                    },
                    ["O1"],
                    selector=_selector("solid", "largest_volume"),
                )
            ],
            [_obligation("O1", "Cut one Y-axis hole.")],
        )

        result = self.run_payload("named-placement-axis", payload)

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        assert result.plan is not None
        tool = result.plan.steps[0].parameters["tool"]
        self.assertEqual(tool["axis_xyz"], [0.0, 1.0, 0.0])
        self.assertEqual(tool["start_xyz_mm"], [0.0, -10.0, 0.0])

    def test_copy_preserves_existing_attachment_overlap(self) -> None:
        source = self.root / "panel-and-button.step"
        panel = cq.Workplane("XY").box(20, 20, 2).val()
        button = cq.Workplane("XY").box(4, 2, 2).translate((0, 0, 1)).val()
        assert isinstance(panel, cq.Shape)
        assert isinstance(button, cq.Shape)
        cq.exporters.export(cq.Compound.makeCompound([panel, button]), str(source))
        payload = _draft(
            [
                _step(
                    "copy-buttons",
                    "copy",
                    {"translations_xyz_mm": [[0.0, 5.0, 0.0], [0.0, -5.0, 0.0]]},
                    ["O1"],
                    selector=_selector("solid", "smallest_volume"),
                )
            ],
            [_obligation("O1", "Add one copied button above and below.")],
        )

        result = self.run_payload("attached-copy", payload, source=source)

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 4)
        self.assertEqual(
            result.execution.steps[0].applied_parameters["attachment_policy"],
            "preserve_source_contact",
        )

    def test_boolean_add_can_consume_immediately_preceding_copy_outputs(self) -> None:
        source = self.root / "panel-button-union.step"
        panel = cq.Workplane("XY").box(20, 20, 2).val()
        button = cq.Workplane("XY").box(4, 2, 2).translate((0, 0, 1)).val()
        assert isinstance(panel, cq.Shape)
        assert isinstance(button, cq.Shape)
        cq.exporters.export(cq.Compound.makeCompound([panel, button]), str(source))
        payload = _draft(
            [
                _step(
                    "copy-buttons",
                    "copy",
                    {"translations_xyz_mm": [[0.0, 5.0, 0.0], [0.0, -5.0, 0.0]]},
                    ["O1"],
                    selector=_selector("solid", "smallest_volume"),
                ),
                _step(
                    "attach-buttons",
                    "boolean_add",
                    {"tool_solids_from_step_id": "copy-buttons"},
                    ["O2"],
                    selector=_selector("solid", "largest_volume"),
                ),
            ],
            [
                _obligation("O1", "Create two button copies."),
                _obligation("O2", "Attach both copies to the panel."),
            ],
        )

        result = self.run_payload("copy-output-union", payload, source=source)

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        assert result.execution is not None
        self.assertEqual(len(result.execution.steps), 2)
        self.assertEqual(result.execution.output_solids, 2)
        self.assertEqual(
            result.execution.steps[1].applied_parameters["tool_source_step_id"],
            "copy-buttons",
        )

    def test_target_audit_records_exact_compiled_handles(self) -> None:
        payload = _draft(
            [
                _step(
                    "extend",
                    "offset_face",
                    {"distance_mm": 2.0},
                    ["O1"],
                    selector=_selector("face", "max_z"),
                )
            ],
            [_obligation("O1", "Extend the selected end face by 2 mm.")],
        )

        result = self.run_payload(
            "target-audit",
            payload,
            execute=False,
            metadata={"render_target_audit": True},
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        assert result.plan is not None
        audit_path = self.root / "target-audit/target_audit_attempt_01/index.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(
            audit["steps"][0]["target_handles"],
            list(result.plan.steps[0].target_handles),
        )
        self.assertEqual(len(audit["steps"][0]["views"]), 7)
        self.assertTrue(
            all(Path(path).is_file() for path in audit["steps"][0]["views"])
        )


if __name__ == "__main__":
    unittest.main()
