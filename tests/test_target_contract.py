"""Public seam tests for handle-free semantic target contracting."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Mapping, Sequence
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
    Operation,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.planner_evidence import build_planner_prompt_evidence
from src.harnesses.neuralcad.target_contract import (
    SemanticTargetContractor,
    TargetContractStatus,
)


def _assert_handle_free(value: object, handles: tuple[str, ...]) -> None:
    """Require public serialized evidence to omit private B-rep vocabulary."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            assert "handle" not in str(key).casefold()
            _assert_handle_free(child, handles)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for child in value:
            _assert_handle_free(child, handles)
    elif isinstance(value, str):
        assert value not in handles


class SemanticTargetContractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        step_path = self.root / "source.step"
        image_path = self.root / "front.png"
        shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
        cq.exporters.export(shape, str(step_path))
        Image.new("RGB", (16, 16), "white").save(image_path)
        base = EditTask(
            request_id="target-contract-box",
            instruction="Round the front-center edge by 0.5 mm.",
            step_path=step_path,
            source_views={"front": image_path},
        )
        self.snapshot = inspect_step(base)
        self.handles = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )[:2]
        groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=self.snapshot.source_sha256,
                member_kind="edge",
                member_handles=(handle,),
                marker_handles=(handle,),
                compatible_operations=(Operation.FILLET_EDGES,),
                semantic_summary=f"Candidate front-edge alternative {index}.",
            )
            for index, handle in enumerate(self.handles, start=1)
        )
        self.task = base.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        group.model_dump(mode="json") for group in groups
                    ],
                    "planner_markers": [
                        {"marker_id": f"C{index:02d}", "handle": handle}
                        for index, handle in enumerate(self.handles, start=1)
                    ],
                    "target_semantics": {
                        "reference_frame": {
                            "terms": ["front", "center"],
                            "resolved": True,
                            "basis": "view_relative",
                            "marker_ids": [],
                        },
                        "target_role": {
                            "role": "front-center rounding edge",
                            "resolved": True,
                            "marker_ids": [],
                        },
                        "operation_intent": {
                            "compatible_operations": ["fillet_edges"],
                            "requested_effect": "round the selected edge",
                        },
                        "obligations": ["Round the intended front-center edge."],
                    },
                }
            }
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _packet(
        self,
        outcome: FocusOutcome,
        selected: tuple[str, ...],
    ) -> PerceptionPacket:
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
                    image_path=str(self.root / "front.png"),
                    image_sha256="0" * 64,
                    group_ids=(group_id,),
                )
                for group_id in selected
            ),
            report=PerceptionReport(
                source_sha256=self.snapshot.source_sha256,
                outcome=outcome,
                candidate_group_ids=("TG01", "TG02"),
                selected_group_ids=selected,
                focus_view_count=0,
                judge_name="test",
                renderer_name="test",
            ),
        )

    def test_focused_semantic_target_locks_without_exposing_brep_handles(self) -> None:
        outcome = SemanticTargetContractor().resolve(
            self.task,
            self.snapshot,
            self._packet(FocusOutcome.FOCUSED, ("TG01",)),
        )

        self.assertEqual(outcome.status, TargetContractStatus.LOCKED)
        assert outcome.contract is not None
        self.assertEqual(outcome.contract.selected_group_id, "TG01")
        self.assertEqual(outcome.contract.marker_ids, ("C01",))
        self.assertEqual(outcome.contract.topology_target.member_count, 1)
        public_value = outcome.model_dump(mode="json")
        _assert_handle_free(public_value, self.handles)
        serialized = json.dumps(public_value, sort_keys=True)
        self.assertNotIn("handle", serialized.casefold())
        for handle in self.handles:
            self.assertNotIn(handle, serialized)

    def test_ambiguous_packet_requires_finite_ticket_then_valid_choice_locks(
        self,
    ) -> None:
        packet = self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
        first = SemanticTargetContractor().resolve(self.task, self.snapshot, packet)

        self.assertEqual(first.status, TargetContractStatus.CLARIFICATION_REQUIRED)
        assert first.clarification is not None
        self.assertEqual(
            tuple(candidate.group_id for candidate in first.clarification.candidates),
            ("TG01", "TG02"),
        )
        resumed_task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "target_choice": {
                        "ticket_id": first.clarification.ticket_id,
                        "candidate_id": "TG02",
                    },
                }
            }
        )
        resumed = SemanticTargetContractor().resolve(
            resumed_task,
            self.snapshot,
            packet,
        )

        self.assertEqual(resumed.status, TargetContractStatus.LOCKED)
        assert resumed.contract is not None
        self.assertEqual(resumed.contract.selected_group_id, "TG02")
        self.assertTrue(resumed.contract.reference_frame.resolved)

    def test_focused_unresolved_view_relative_frame_returns_finite_clarification(
        self,
    ) -> None:
        base_semantics = self.task.metadata["target_semantics"]
        assert isinstance(base_semantics, dict)
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "target_semantics": {
                        **base_semantics,
                        "reference_frame": {
                            "terms": ["front", "center"],
                            "resolved": False,
                            "basis": "view_relative",
                            "marker_ids": [],
                        },
                    },
                }
            }
        )
        outcome = SemanticTargetContractor().resolve(
            task,
            self.snapshot,
            self._packet(FocusOutcome.FOCUSED, ("TG01",)),
        )

        self.assertEqual(outcome.status, TargetContractStatus.CLARIFICATION_REQUIRED)
        assert outcome.clarification is not None
        self.assertEqual(len(outcome.clarification.candidates), 2)

    def test_unavailable_packet_and_stale_choice_abstain(self) -> None:
        unavailable = SemanticTargetContractor().resolve(
            self.task,
            self.snapshot,
            self._packet(FocusOutcome.UNAVAILABLE, ()),
        )
        self.assertEqual(unavailable.status, TargetContractStatus.ABSTAINED)
        assert unavailable.failure is not None
        self.assertEqual(unavailable.failure.code, "perception_unavailable")

        ambiguous = self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02"))
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "target_choice": {
                        "ticket_id": "TC-0000000000000000",
                        "candidate_id": "TG01",
                    },
                }
            }
        )
        stale = SemanticTargetContractor().resolve(task, self.snapshot, ambiguous)
        self.assertEqual(stale.status, TargetContractStatus.ABSTAINED)
        assert stale.failure is not None
        self.assertEqual(stale.failure.code, "stale_target_choice")

    def test_public_contract_abstains_when_candidate_summary_leaks_handle(self) -> None:
        raw_groups = self.task.metadata["candidate_target_groups"]
        assert isinstance(raw_groups, list)
        leaking_groups = [dict(group) for group in raw_groups]
        leaking_groups[0]["semantic_summary"] = f"Leaked {self.handles[0]}"
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "candidate_target_groups": leaking_groups,
                }
            }
        )

        outcome = SemanticTargetContractor().resolve(
            task,
            self.snapshot,
            self._packet(FocusOutcome.AMBIGUOUS, ("TG01", "TG02")),
        )

        self.assertEqual(outcome.status, TargetContractStatus.ABSTAINED)
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.code, "private_topology_leak")

    def test_model_prompt_redacts_handle_in_mutable_contract_metadata(self) -> None:
        outcome = SemanticTargetContractor().resolve(
            self.task,
            self.snapshot,
            self._packet(FocusOutcome.FOCUSED, ("TG01",)),
        )
        assert outcome.contract is not None
        contract = outcome.contract.model_dump(mode="json")
        contract["mechanical_role"]["role"] = f"malformed {self.handles[0]}"
        task = self.task.model_copy(
            update={
                "metadata": {
                    **self.task.metadata,
                    "semantic_target_contract": contract,
                }
            }
        )

        evidence = build_planner_prompt_evidence(
            task,
            self.snapshot,
            (),
            {"type": "object"},
            inventory_mode="compact",
        )

        self.assertNotIn(self.handles[0], evidence.user_prompt)
        self.assertIn("<private-topology>", evidence.user_prompt)


if __name__ == "__main__":
    unittest.main()
