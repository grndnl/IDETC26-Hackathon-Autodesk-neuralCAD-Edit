"""Public Harness seam tests for target contracting before planning."""

from __future__ import annotations

import json
from hashlib import sha256
import tempfile
import unittest
from pathlib import Path
from typing import cast

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.active_perception import (
    FocusHypothesis,
    FocusOutcome,
    FocusView,
    PerceptionPacket,
    PerceptionReport,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    HarnessStatus,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.interaction import InteractionPolicy
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.target_contract import SemanticTargetContractor


class _PacketPerception:
    def __init__(self, packet: PerceptionPacket) -> None:
        self.packet = packet

    def perceive(self, task, snapshot, output_dir):
        return self.packet


class _RecordingPlanner:
    name = "recording-target-contract-planner"
    metadata = PlannerMetadata(model="deterministic-target-contract")

    def __init__(self, *, group_id: str = "TG02", operation: str = "fillet_edges"):
        self.group_id = group_id
        self.operation = operation
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        parameters = (
            {"radius_mm": 0.5, "execution_policy": "exact"}
            if self.operation == "fillet_edges"
            else {"distance_mm": 0.5, "execution_policy": "exact"}
        )
        if self.operation != "fillet_edges":
            groups = task.metadata["candidate_target_groups"]
            handles = groups[0]["member_handles"]
            return {
                "source_sha256": snapshot.source_sha256,
                "summary": "Attempt to bypass the semantic target contract.",
                "steps": [
                    {
                        "step_id": "S01",
                        "operation": self.operation,
                        "target_handles": handles,
                        "parameters": parameters,
                    }
                ],
                "success_criteria": ["The bypassed target is edited."],
            }
        return {
            "task_summary": "Use only the semantic target contract.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": self.operation,
                    "target_description": "The contracted target group.",
                    "target_selector": {
                        "kind": "edge",
                        "candidate_group_ids": [self.group_id],
                    },
                    "parameters": parameters,
                    "rationale": "Obey the immutable target lock.",
                }
            ],
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["The contracted target is edited."],
            "assumptions": [],
            "uncertainties": [],
        }


class _AutonomousTargetVariantPlanner:
    name = "autonomous-target-variant-planner"
    metadata = PlannerMetadata(model="deterministic-autonomous-target-variants")

    def __init__(self) -> None:
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)

        def variant(group_id: str) -> dict[str, object]:
            return {
                "variant_id": f"choose-{group_id}",
                "assumptions": [
                    f"Assume {group_id} is the requested front-center edge."
                ],
                "varied_parameters": {},
                "plan": {
                    "task_summary": f"Round candidate {group_id}.",
                    "steps": [
                        {
                            "step_id": "S01",
                            "operation": "fillet_edges",
                            "target_description": f"Candidate {group_id}.",
                            "target_selector": {
                                "kind": "edge",
                                "candidate_group_ids": [group_id],
                            },
                            "parameters": {
                                "radius_mm": 0.5,
                                "execution_policy": "exact",
                            },
                            "rationale": "Bind one source-frozen visual candidate.",
                        }
                    ],
                    "constraints": ["Preserve unrelated geometry."],
                    "success_criteria": ["The assumed target edge is rounded."],
                    "assumptions": [
                        f"Assume {group_id} is the requested front-center edge."
                    ],
                    "uncertainties": [],
                },
            }

        return {
            "contract": {
                "objective": "Round the visually intended front-center edge.",
                "hard_constraints": ["Use a source-frozen candidate edge."],
                "invariants": ["Preserve unrelated geometry."],
                "missing_decisions": ["Which candidate is front-center."],
                "assumptions": [],
                "route": "concept_branches",
            },
            "variants": [variant("TG02"), variant("TG01")],
        }


class _NoTargetBypassPlanner:
    name = "no-target-bypass-planner"
    metadata = PlannerMetadata(model="deterministic-target-contract")

    def propose(self, task, snapshot, feedback):
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Create unrelated geometry without naming the locked target.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "create_primitive",
                    "parameters": {
                        "primitive_kind": "box",
                        "size_x_mm": 1.0,
                        "size_y_mm": 1.0,
                        "size_z_mm": 1.0,
                    },
                }
            ],
            "success_criteria": ["Unrelated geometry is created."],
        }


class _SelectorHandleMismatchPlanner:
    name = "selector-handle-mismatch-planner"
    metadata = PlannerMetadata(model="deterministic-target-contract")

    def __init__(self, wrong_handle: str) -> None:
        self.wrong_handle = wrong_handle

    def propose(self, task, snapshot, feedback):
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Pair the lock selector with unrelated direct topology.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_handles": [self.wrong_handle],
                    "target_selector": {
                        "kind": "edge",
                        "candidate_group_ids": ["TG02"],
                    },
                    "parameters": {
                        "radius_mm": 0.5,
                        "execution_policy": "exact",
                    },
                }
            ],
            "success_criteria": ["The unrelated direct handle is edited."],
        }


class TargetContractHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="neuralcad-target-contract-harness-"
        )
        self.root = Path(self.temporary.name)
        step_path = self.root / "source.step"
        view_path = self.root / "front.png"
        shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
        cq.exporters.export(shape, str(step_path))
        Image.new("RGB", (32, 32), "white").save(view_path)
        self.view_path = view_path
        base = EditTask(
            request_id="target-contract-harness-box",
            instruction="Round the front-center edge by 0.5 mm.",
            step_path=step_path,
            source_views={"front": view_path},
        )
        snapshot = inspect_step(base)
        handles = tuple(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )[:2]
        groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=snapshot.source_sha256,
                member_kind="edge",
                member_handles=(handle,),
                marker_handles=(handle,),
                compatible_operations=(Operation.FILLET_EDGES,),
                semantic_summary=f"Candidate edge {index}.",
            )
            for index, handle in enumerate(handles, start=1)
        )
        self.handles = handles
        self.task = base.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        group.model_dump(mode="json") for group in groups
                    ],
                    "planner_markers": [
                        {"marker_id": f"C{index:02d}", "handle": handle}
                        for index, handle in enumerate(handles, start=1)
                    ],
                    "target_semantics": {
                        "reference_frame": {
                            "terms": ["front", "center"],
                            "resolved": True,
                            "basis": "view_relative",
                            "marker_ids": [],
                        },
                        "operation_intent": {
                            "compatible_operations": ["fillet_edges"],
                            "requested_effect": "round the selected edge",
                        },
                    },
                }
            }
        )
        self.snapshot = inspect_step(self.task)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _packet(self, outcome: FocusOutcome, selected: tuple[str, ...]):
        hypotheses = tuple(
            FocusHypothesis(
                group_id=f"TG{index:02d}",
                member_kind="edge",
                member_count=1,
                semantic_summary=f"Candidate {index}.",
                marker_ids=(f"C{index:02d}",),
            )
            for index in range(1, 3)
        )
        return PerceptionPacket(
            request_id=self.task.request_id,
            source_sha256=self.snapshot.source_sha256,
            outcome=outcome,
            hypotheses=hypotheses,
            selected_group_ids=selected,
            focus_views=tuple(
                FocusView(
                    name=f"focus_{group_id}",
                    parent_view_name="front",
                    image_path=str(self.view_path),
                    image_sha256=sha256(self.view_path.read_bytes()).hexdigest(),
                    group_ids=(group_id,),
                )
                for group_id in selected
            ),
            report=PerceptionReport(
                source_sha256=self.snapshot.source_sha256,
                outcome=outcome,
                candidate_group_ids=("TG01", "TG02"),
                selected_group_ids=selected,
                focus_view_count=len(selected),
                judge_name="test",
                renderer_name="test",
            ),
        )

    def test_ambiguous_target_returns_finite_ticket_before_planner(self) -> None:
        planner = _RecordingPlanner()
        result = Harness(
            planner=planner,
            perception=_PacketPerception(
                self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
            ),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=InteractionPolicy(enabled=True),
        ).run(self.task, self.root / "ambiguous")

        self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
        self.assertEqual(result.failure_stage, "target_contract")
        self.assertEqual(result.target_contract_status, "clarification_required")
        self.assertEqual(result.unresolved_parameters, ("target_choice",))
        self.assertIsNotNone(result.target_clarification_ticket_id)
        self.assertEqual(
            result.target_clarification_candidate_ids,
            ("TG01", "TG02"),
        )
        ticket = result.interaction_ticket
        self.assertIsNotNone(ticket)
        assert ticket is not None
        self.assertEqual(ticket.reason, "target_grounding")
        self.assertEqual(ticket.round, 1)
        self.assertEqual(len(ticket.questions), 1)
        self.assertEqual(
            tuple(option.option_id for option in ticket.questions[0].options),
            ("TG01", "TG02"),
        )
        self.assertTrue(ticket.resume_token.startswith("IR-"))
        self.assertEqual(planner.tasks, [])
        artifact = Path(result.target_contract_artifact or "")
        self.assertTrue(artifact.is_file())
        serialized = artifact.read_text()
        self.assertIn("TG01", serialized)
        self.assertIn("TG02", serialized)
        for handle in self.handles:
            self.assertNotIn(handle, serialized)
            self.assertNotIn(
                handle,
                json.dumps(ticket.model_dump(mode="json"), sort_keys=True),
            )

    def test_ticket_choice_locks_group_and_reaches_planner(self) -> None:
        packet = self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
        first = Harness(
            planner=_RecordingPlanner(),
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=InteractionPolicy(enabled=True),
        ).run(self.task, self.root / "ticket")
        artifact = json.loads(Path(first.target_contract_artifact or "").read_text())
        ticket_id = artifact["clarification"]["ticket_id"]
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "target_choice": {
                        "ticket_id": ticket_id,
                        "candidate_id": "TG02",
                    },
                }
            }
        )
        planner = _RecordingPlanner(group_id="TG02")
        result = Harness(
            planner=planner,
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
        ).run(task, self.root / "resumed")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.target_contract_status, "locked")
        self.assertEqual(len(planner.tasks), 1)
        planning_task = planner.tasks[0]
        groups = planning_task.metadata["candidate_target_groups"]
        self.assertEqual([group["group_id"] for group in groups], ["TG02"])
        contract = planning_task.metadata["semantic_target_contract"]
        self.assertEqual(contract["selected_group_id"], "TG02")

    def test_generic_ticket_response_resumes_as_immutable_target_choice(self) -> None:
        packet = self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
        policy = InteractionPolicy(enabled=True)
        first = Harness(
            planner=_RecordingPlanner(),
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=policy,
        ).run(self.task, self.root / "generic-ticket")
        ticket = first.interaction_ticket
        assert ticket is not None
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "interaction_resume": {
                        "ticket": ticket.model_dump(mode="json"),
                        "response": {
                            "ticket_id": ticket.ticket_id,
                            "resume_token": ticket.resume_token,
                            "disposition": "answered",
                            "answers": [
                                {
                                    "question_id": "Q01",
                                    "selected_option_id": "TG02",
                                    "answer_text": "Use the second marked edge, TG02.",
                                }
                            ],
                        },
                    },
                }
            }
        )
        planner = _RecordingPlanner(group_id="TG02")

        result = Harness(
            planner=planner,
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=policy,
        ).run(task, self.root / "generic-resumed")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "resumed")
        contract = result.clarification_contract
        self.assertIsNotNone(contract)
        assert contract is not None
        self.assertEqual(contract.constraints[0].selected_option_id, "TG02")
        self.assertEqual(contract.constraints[0].provenance, "requester")
        planning_contract = planner.tasks[0].metadata["clarification_contract"]
        self.assertEqual(
            planning_contract["constraints"][0]["answer_text"],
            "Use the second marked edge, TG02.",
        )

    def test_interaction_off_routes_target_ambiguity_to_bounded_variants(self) -> None:
        planner = _AutonomousTargetVariantPlanner()
        result = Harness(
            planner=planner,
            perception=_PacketPerception(
                self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
            ),
            target_contractor=SemanticTargetContractor(),
        ).run(self.task, self.root / "autonomous-target")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "autonomous")
        self.assertIsNone(result.interaction_ticket)
        self.assertEqual(result.selected_variant_id, "choose-TG02")
        self.assertEqual(len(result.plan_variants), 2)
        self.assertEqual(
            result.interaction_assumptions,
            ("Assume TG02 is the requested front-center edge.",),
        )
        self.assertEqual(len(planner.tasks), 1)
        groups = planner.tasks[0].metadata["candidate_target_groups"]
        self.assertEqual(
            [group["group_id"] for group in groups],
            ["TG01", "TG02"],
        )

    def test_no_response_falls_back_to_autonomous_variants(self) -> None:
        packet = self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
        policy = InteractionPolicy(enabled=True)
        first = Harness(
            planner=_RecordingPlanner(),
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=policy,
        ).run(self.task, self.root / "fallback-ticket")
        ticket = first.interaction_ticket
        assert ticket is not None
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "interaction_resume": {
                        "ticket": ticket.model_dump(mode="json"),
                        "response": {
                            "ticket_id": ticket.ticket_id,
                            "resume_token": ticket.resume_token,
                            "disposition": "no_response",
                            "answers": [],
                        },
                    },
                }
            }
        )

        result = Harness(
            planner=_AutonomousTargetVariantPlanner(),
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
            interaction_policy=policy,
        ).run(task, self.root / "fallback-run")

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "fallback")
        self.assertEqual(result.selected_variant_id, "choose-TG02")
        self.assertEqual(
            result.interaction_assumptions,
            ("Assume TG02 is the requested front-center edge.",),
        )

    def test_locked_contract_rejects_wrong_operation_before_execution(self) -> None:
        packet = self._packet(FocusOutcome.FOCUSED, ("TG02",))
        planner = _RecordingPlanner(group_id="TG02", operation="chamfer_edges")
        result = Harness(
            planner=planner,
            max_attempts=1,
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
        ).run(self.task, self.root / "wrong-operation")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "preflight")
        self.assertEqual(
            result.attempts[0].issues[0].code,
            "semantic_target_lock_violation",
        )

    def test_locked_contract_rejects_no_target_operation_bypass(self) -> None:
        packet = self._packet(FocusOutcome.FOCUSED, ("TG02",))
        result = Harness(
            planner=_NoTargetBypassPlanner(),
            max_attempts=1,
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
        ).run(self.task, self.root / "no-target-bypass")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "preflight")
        self.assertEqual(
            result.attempts[0].issues[0].code,
            "semantic_target_lock_violation",
        )

    def test_locked_contract_rejects_selector_handle_mismatch(self) -> None:
        packet = self._packet(FocusOutcome.FOCUSED, ("TG02",))
        result = Harness(
            planner=_SelectorHandleMismatchPlanner(self.handles[0]),
            max_attempts=1,
            perception=_PacketPerception(packet),
            target_contractor=SemanticTargetContractor(),
        ).run(self.task, self.root / "selector-handle-mismatch")

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "preflight")
        self.assertEqual(
            result.attempts[0].issues[0].code,
            "semantic_target_lock_violation",
        )


if __name__ == "__main__":
    unittest.main()
