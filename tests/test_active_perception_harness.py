"""Integration tests for active perception through ``Harness.run``."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.active_perception import (
    ActivePerception,
    FocusDecision,
    FocusOutcome,
    FocusRender,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    HarnessStatus,
    InteractionPolicy,
    Operation,
    PlannerMetadata,
)
from src.harnesses.neuralcad.live_models import ModelCallRecord
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.runner import Harness


class _SelectSecondGroup:
    name = "select-second-group"

    def choose(self, request):
        return FocusDecision(
            source_sha256=request.source_sha256,
            outcome=FocusOutcome.FOCUSED,
            group_ids=("TG02",),
            rationale="The second marked edge matches the requested location.",
        )


class _SequentialFocusJudge:
    name = "sequential-focus-judge"

    def __init__(self, selections: tuple[tuple[str, ...], ...]) -> None:
        self._selections = selections
        self.requests = []

    def choose(self, request):
        self.requests.append(request)
        group_ids = self._selections[len(self.requests) - 1]
        return FocusDecision(
            source_sha256=request.source_sha256,
            outcome=FocusOutcome.FOCUSED,
            group_ids=group_ids,
            rationale="The requested semantic target is the selected marked group.",
        )


class _ScriptedFocusJudge:
    def __init__(
        self,
        *,
        name: str,
        outcome: FocusOutcome,
        group_ids: tuple[str, ...],
        request_sha256: str,
    ) -> None:
        self.name = name
        self._outcome = outcome
        self._group_ids = group_ids
        self._request_sha256 = request_sha256
        self.requests = []
        self._records: list[ModelCallRecord] = []

    def choose(self, request):
        self.requests.append(request)
        self._records.append(
            ModelCallRecord(
                sequence=len(self._records) + 1,
                provider="openai",
                model="deterministic-focus-test",
                purpose="target_grounding",
                request_sha256=self._request_sha256,
                system_prompt="Test-only visual grounding adapter.",
                user_prompt="Test-only visual grounding request.",
                duration_ms=0,
            )
        )
        return FocusDecision(
            source_sha256=request.source_sha256,
            outcome=self._outcome,
            group_ids=self._group_ids,
            rationale="The deterministic test fixture selected these candidates.",
        )

    def drain_call_records(self) -> tuple[ModelCallRecord, ...]:
        records = tuple(self._records)
        self._records.clear()
        return records


class _WriteFocusView:
    name = "write-focus-view"

    def render(self, task, snapshot, groups, output_dir):
        return tuple(
            FocusRender(
                name=f"focus_{group.group_id}",
                parent_view_name="front",
                image_path=str(
                    _write_focus_image(output_dir / f"focus_{group.group_id}.png")
                ),
                group_ids=(group.group_id,),
            )
            for group in groups
        )


def _write_focus_image(path: Path) -> Path:
    Image.new("RGB", (64, 64), "white").save(path)
    return path


class _RecordingPlanner:
    name = "recording-planner"
    metadata = PlannerMetadata(model="deterministic-recording-planner")

    def __init__(self) -> None:
        self.tasks = []
        self.snapshots = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        self.snapshots.append(snapshot)
        return {
            "task_summary": "Round the actively grounded edge.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_description": "The actively grounded front-center edge.",
                    "target_selector": {
                        "kind": "edge",
                        "candidate_group_ids": ["TG02"],
                    },
                    "parameters": {
                        "radius_mm": 0.5,
                        "execution_policy": "exact",
                    },
                    "rationale": "Use the focused target group selected before planning.",
                }
            ],
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["The selected edge is rounded."],
        }


class _MultiGroupPlanner:
    name = "multi-group-planner"
    metadata = PlannerMetadata(model="deterministic-multi-group-planner")

    def __init__(self) -> None:
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        return {
            "task_summary": "Round both semantically resolved hole-edge groups.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_description": "Both resolved target edge families.",
                    "target_selector": {
                        "kind": "edge",
                        "scope": "multiple",
                        "candidate_group_ids": ["TG01", "TG02"],
                    },
                    "parameters": {
                        "radius_mm": 0.5,
                        "execution_policy": "exact",
                    },
                    "rationale": "The plural request resolves to both groups.",
                }
            ],
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["Both resolved edge families are rounded."],
        }


class _FocusedThenDeferredPlanner:
    name = "focused-then-deferred-planner"
    metadata = PlannerMetadata(model="deterministic-focused-deferred-planner")

    def propose(self, task, snapshot, feedback):
        return {
            "task_summary": "Edit the focused edge, then a fresh runtime edge.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_description": "The focused source edge.",
                    "target_selector": {
                        "kind": "edge",
                        "candidate_group_ids": ["TG02"],
                    },
                    "parameters": {"radius_mm": 0.5},
                    "rationale": "Use the source lock first.",
                },
                {
                    "step_id": "S02",
                    "operation": "fillet_edges",
                    "target_description": "A later runtime-created edge.",
                    "target_selector": {
                        "kind": "edge",
                        "geometry_type": "LINE",
                        "rank_by": "longest",
                        "defer_to_runtime": True,
                    },
                    "parameters": {"radius_mm": 0.25},
                    "rationale": "Resolve only after the first checkpoint exists.",
                },
            ],
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["Both requested rounds are planned."],
        }


class _LockViolatingPlanner:
    name = "lock-violating-planner"
    metadata = PlannerMetadata(model="deterministic-lock-violating-planner")

    def __init__(self, selector: Mapping[str, object]) -> None:
        self.selector = selector
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Attempt to bypass the focused target lock.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_selector": self.selector,
                    "parameters": {
                        "radius_mm": 0.5,
                        "execution_policy": "exact",
                    },
                }
            ],
            "success_criteria": ["The selected edge is rounded."],
        }


class _PlannerTargetChallenge:
    name = "planner-target-challenge"
    metadata = PlannerMetadata(model="deterministic-target-challenge-planner")

    def __init__(self) -> None:
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        groups = task.metadata.get("candidate_target_groups", [])
        selected = [
            group.get("group_id") for group in groups if isinstance(group, dict)
        ]
        first_edge = next(
            feature for feature in snapshot.features if feature.kind == "edge"
        )
        selector = (
            {"kind": "edge", "candidate_group_ids": ["TG01"]}
            if selected == ["TG01"]
            else {
                "kind": "edge",
                "geometry_type": first_edge.geometry_type,
                "center_near_xyz_mm": first_edge.center_xyz_mm,
                "center_tolerance_mm": 0.001,
            }
        )
        return {
            "task_summary": "Round the source edge that best matches the request.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "fillet_edges",
                    "target_description": "The first source edge, not TG02.",
                    "target_selector": selector,
                    "parameters": {
                        "radius_mm": 0.5,
                        "execution_policy": "exact",
                    },
                    "rationale": "The source inventory identifies the requested edge.",
                }
            ],
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["The challenged edge receives the fillet."],
        }


class _SolidPlannerTargetChallenge:
    name = "solid-planner-target-challenge"
    metadata = PlannerMetadata(model="deterministic-solid-target-challenge")

    def __init__(self) -> None:
        self.tasks = []

    def propose(self, task, snapshot, feedback):
        self.tasks.append(task)
        groups = task.metadata.get("candidate_target_groups", [])
        selected = [
            group.get("group_id") for group in groups if isinstance(group, dict)
        ]
        challenged = selected == ["TG99"]
        return {
            "task_summary": "Copy the source component identified by the request.",
            "steps": [
                {
                    "step_id": "S01",
                    "operation": "copy",
                    "target_description": "The second source solid.",
                    "target_selector": (
                        {"kind": "face", "candidate_group_ids": ["TG99"]}
                        if challenged
                        else {"kind": "solid", "source_refs": ["S002"]}
                    ),
                    "parameters": {"translations_xyz_mm": [[0.0, 0.0, 15.0]]},
                    "rationale": "Copy the complete source component once.",
                }
            ],
            "constraints": ["Preserve both source components."],
            "success_criteria": ["One translated component copy exists."],
        }


class ActivePerceptionHarnessTests(unittest.TestCase):
    def _two_group_task(self, root: Path) -> EditTask:
        step_path = root / "source.step"
        source_view = root / "front.png"
        shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
        cq.exporters.export(shape, str(step_path))
        Image.new("RGB", (64, 64), "white").save(source_view)
        base_task = EditTask(
            request_id="active-harness-box",
            instruction="Round the front-center edge by 0.5 mm.",
            step_path=step_path,
            source_views={"front": source_view},
        )
        snapshot = inspect_step(base_task)
        edges = [feature for feature in snapshot.features if feature.kind == "edge"][:2]
        groups = [
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=snapshot.source_sha256,
                member_kind="edge",
                member_handles=(edge.handle,),
                marker_handles=(edge.handle,),
                compatible_operations=(Operation.FILLET_EDGES,),
                semantic_summary=f"Candidate edge {index}.",
            )
            for index, edge in enumerate(edges, start=1)
        ]
        return base_task.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        group.model_dump(mode="json") for group in groups
                    ],
                    "planner_markers": [
                        {"marker_id": f"C{index:02d}", "handle": edge.handle}
                        for index, edge in enumerate(edges, start=1)
                    ],
                }
            }
        )

    def test_focused_result_filters_groups_and_augments_planner_views(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-active-harness-") as raw:
            root = Path(raw)
            step_path = root / "source.step"
            source_view = root / "front.png"
            shape = cast(cq.Shape, cq.Workplane("XY").box(20, 12, 8).val())
            cq.exporters.export(shape, str(step_path))
            Image.new("RGB", (64, 64), "white").save(source_view)
            base_task = EditTask(
                request_id="active-harness-box",
                instruction="Round the front-center edge by 0.5 mm.",
                step_path=step_path,
                source_views={"front": source_view},
            )
            snapshot = inspect_step(base_task)
            edges = [
                feature for feature in snapshot.features if feature.kind == "edge"
            ][:2]
            groups = [
                CandidateTargetGroup(
                    group_id=f"TG{index:02d}",
                    source_sha256=snapshot.source_sha256,
                    member_kind="edge",
                    member_handles=(edge.handle,),
                    marker_handles=(edge.handle,),
                    compatible_operations=(Operation.FILLET_EDGES,),
                    semantic_summary=f"Candidate edge {index}.",
                )
                for index, edge in enumerate(edges, start=1)
            ]
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [
                            group.model_dump(mode="json") for group in groups
                        ],
                        "planner_markers": [
                            {"marker_id": f"C{index:02d}", "handle": edge.handle}
                            for index, edge in enumerate(edges, start=1)
                        ],
                    }
                }
            )
            planner = _RecordingPlanner()

            result = Harness(
                planner=planner,
                perception=ActivePerception(
                    _SelectSecondGroup(),
                    _WriteFocusView(),
                ),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(result.perception_outcome, "focused")
            self.assertTrue(Path(result.perception_artifact or "").is_file())
            self.assertEqual(
                [
                    group["group_id"]
                    for group in planner.tasks[0].metadata["candidate_target_groups"]
                ],
                ["TG02"],
            )
            self.assertEqual(
                tuple(view.name for view in planner.snapshots[0].views),
                ("front", "focus_TG02"),
            )
            original_markers = task.metadata["planner_markers"]
            assert isinstance(original_markers, list)
            self.assertEqual(
                planner.tasks[0].metadata["planner_markers"],
                original_markers[1:],
            )

    def test_focused_run_rejects_unlocked_target_selectors_before_execution(
        self,
    ) -> None:
        cases = (
            (
                "selected-marker-without-group",
                {"kind": "edge", "view_markers": ["C02"]},
            ),
            (
                "nonselected-marker",
                {"kind": "edge", "view_markers": ["C01"]},
            ),
            (
                "nonselected-group",
                {"kind": "edge", "candidate_group_ids": ["TG01"]},
            ),
        )
        for label, selector in cases:
            with (
                self.subTest(label=label),
                tempfile.TemporaryDirectory(
                    prefix="neuralcad-active-harness-lock-"
                ) as raw,
            ):
                root = Path(raw)
                task = self._two_group_task(root)
                planner = _LockViolatingPlanner(selector)

                result = Harness(
                    planner=planner,
                    perception=ActivePerception(
                        _SelectSecondGroup(),
                        _WriteFocusView(),
                    ),
                    execute=True,
                    max_attempts=1,
                ).run(task, root / "run")

                self.assertEqual(result.status, HarnessStatus.FAILED)
                self.assertEqual(result.failure_stage, "preflight")
                self.assertEqual(len(result.attempts), 1)
                self.assertEqual(
                    result.attempts[0].issues[0].code,
                    "focused_target_lock_violation",
                )
                self.assertFalse((root / "run" / "candidate.step").exists())

    def test_source_grounded_planner_challenge_is_rechecked_by_perception(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix="neuralcad-active-harness-challenge-"
        ) as raw:
            root = Path(raw)
            task = self._two_group_task(root)
            planner = _PlannerTargetChallenge()
            judge = _SequentialFocusJudge((("TG02",), ("TG01",)))

            result = Harness(
                planner=planner,
                perception=ActivePerception(judge, _WriteFocusView()),
                max_attempts=2,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(len(planner.tasks), 2)
            self.assertEqual(len(judge.requests), 2)
            self.assertTrue(
                (
                    root
                    / "run"
                    / "target_challenge_attempt_01"
                    / "04_perception_packet.json"
                ).is_file()
            )
            self.assertIsNotNone(result.plan)
            assert result.plan is not None
            self.assertIsNotNone(result.plan.steps[0].target_selector)
            assert result.plan.steps[0].target_selector is not None
            self.assertEqual(
                result.plan.steps[0].target_selector.candidate_group_ids,
                ("TG01",),
            )

    def test_focused_lock_allows_empty_deferred_runtime_targets(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="neuralcad-active-harness-deferred-"
        ) as raw:
            root = Path(raw)
            task = self._two_group_task(root)

            result = Harness(
                planner=_FocusedThenDeferredPlanner(),
                perception=ActivePerception(_SelectSecondGroup(), _WriteFocusView()),
                max_attempts=1,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertIsNotNone(result.plan)
            assert result.plan is not None
            self.assertEqual(result.plan.steps[1].target_handles, ())

    def test_missing_component_candidate_is_synthesized_for_arbitration(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="neuralcad-active-solid-challenge-"
        ) as raw:
            root = Path(raw)
            step_path = root / "source.step"
            source_view = root / "front.png"
            first = cq.Solid.makeBox(10.0, 8.0, 6.0)
            second = cq.Solid.makeBox(
                12.0,
                6.0,
                4.0,
                cq.Vector(25.0, 0.0, 0.0),
            )
            cq.exporters.export(
                cq.Compound.makeCompound([first, second]),
                str(step_path),
            )
            Image.new("RGB", (64, 64), "white").save(source_view)
            base_task = EditTask(
                request_id="solid-target-challenge",
                instruction="Copy the second component once.",
                step_path=step_path,
                source_views={"front": source_view},
            )
            snapshot = inspect_step(base_task)
            solids = [
                feature for feature in snapshot.features if feature.kind == "solid"
            ]
            incumbent_face = next(
                feature
                for feature in snapshot.features
                if feature.kind == "face"
                and solids[0].handle in feature.owner_solid_handles
            )
            incumbent = CandidateTargetGroup(
                group_id="TG01",
                source_sha256=snapshot.source_sha256,
                member_kind="face",
                member_handles=(incumbent_face.handle,),
                marker_handles=(incumbent_face.handle,),
                compatible_operations=(Operation.COPY,),
                operation_target_handles={Operation.COPY.value: (solids[0].handle,)},
                semantic_summary="The initially focused first component.",
            )
            task = base_task.model_copy(
                update={
                    "metadata": {
                        "candidate_target_groups": [incumbent.model_dump(mode="json")],
                        "planner_markers": [
                            {"marker_id": "C01", "handle": incumbent_face.handle}
                        ],
                    }
                }
            )
            planner = _SolidPlannerTargetChallenge()
            judge = _SequentialFocusJudge((("TG01",), ("TG99",)))

            result = Harness(
                planner=planner,
                perception=ActivePerception(judge, _WriteFocusView()),
                max_attempts=2,
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(len(planner.tasks), 2)
            challenged_groups = planner.tasks[1].metadata["candidate_target_groups"]
            self.assertEqual(
                [group["group_id"] for group in challenged_groups],
                ["TG99"],
            )
            self.assertIsNotNone(result.plan)
            assert result.plan is not None
            self.assertEqual(
                result.plan.steps[0].target_handles,
                (solids[1].handle,),
            )

    def test_scout_render_confirmation_reaches_planner_and_records_both_calls(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-active-confirm-") as raw:
            root = Path(raw)
            task = self._two_group_task(root)
            planner = _RecordingPlanner()
            scout = _ScriptedFocusJudge(
                name="scout",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="1" * 64,
            )
            confirmation = _ScriptedFocusJudge(
                name="confirmation",
                outcome=FocusOutcome.FOCUSED,
                group_ids=("TG02",),
                request_sha256="2" * 64,
            )

            result = Harness(
                planner=planner,
                perception=ActivePerception(
                    scout,
                    _WriteFocusView(),
                    confirmation_judge=confirmation,
                    max_hypotheses=2,
                ),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(len(planner.tasks), 1)
            self.assertEqual(
                [
                    group["group_id"]
                    for group in planner.tasks[0].metadata["candidate_target_groups"]
                ],
                ["TG02"],
            )
            self.assertEqual(len(scout.requests), 1)
            self.assertEqual(len(confirmation.requests), 1)
            self.assertEqual(
                tuple(view.name for view in confirmation.requests[0].canonical_views),
                ("focus_TG01", "focus_TG02", "context_front"),
            )
            self.assertEqual(
                confirmation.requests[0].prior_rationale,
                "The deterministic test fixture selected these candidates.",
            )
            self.assertTrue(
                (
                    root / "run" / "active_perception" / "04_perception_packet.json"
                ).is_file()
            )
            first_call = json.loads(
                (root / "run" / "perception_model_call_01.json").read_text(
                    encoding="utf-8"
                )
            )
            second_call = json.loads(
                (root / "run" / "perception_model_call_02.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(first_call["request_sha256"], "1" * 64)
            self.assertEqual(second_call["request_sha256"], "2" * 64)

    def test_confirmation_can_resolve_a_plural_target_without_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-active-plural-") as raw:
            root = Path(raw)
            task = self._two_group_task(root)
            planner = _MultiGroupPlanner()
            scout = _ScriptedFocusJudge(
                name="scout",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="7" * 64,
            )
            confirmation = _ScriptedFocusJudge(
                name="confirmation",
                outcome=FocusOutcome.FOCUSED,
                group_ids=("TG01", "TG02"),
                request_sha256="8" * 64,
            )

            result = Harness(
                planner=planner,
                perception=ActivePerception(
                    scout,
                    _WriteFocusView(),
                    confirmation_judge=confirmation,
                    max_hypotheses=2,
                ),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(result.perception_outcome, "focused")
            self.assertEqual(result.interaction_state, "not_needed")
            self.assertEqual(
                [
                    group["group_id"]
                    for group in planner.tasks[0].metadata["candidate_target_groups"]
                ],
                ["TG01", "TG02"],
            )

    def test_ambiguous_confirmation_routes_to_planner_when_interaction_is_off(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-active-autonomous-") as raw:
            root = Path(raw)
            task = self._two_group_task(root)
            planner = _RecordingPlanner()
            scout = _ScriptedFocusJudge(
                name="scout",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="5" * 64,
            )
            confirmation = _ScriptedFocusJudge(
                name="confirmation",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="6" * 64,
            )

            result = Harness(
                planner=planner,
                perception=ActivePerception(
                    scout,
                    _WriteFocusView(),
                    confirmation_judge=confirmation,
                    max_hypotheses=2,
                ),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
            self.assertEqual(result.interaction_state, "autonomous")
            self.assertEqual(len(planner.tasks), 1)
            self.assertEqual(
                [
                    group["group_id"]
                    for group in planner.tasks[0].metadata["candidate_target_groups"]
                ],
                ["TG01", "TG02"],
            )

    def test_ambiguous_confirmation_stops_before_planner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-active-ambiguous-") as raw:
            root = Path(raw)
            task = self._two_group_task(root)
            planner = _RecordingPlanner()
            scout = _ScriptedFocusJudge(
                name="scout",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="3" * 64,
            )
            confirmation = _ScriptedFocusJudge(
                name="confirmation",
                outcome=FocusOutcome.AMBIGUOUS,
                group_ids=("TG01", "TG02"),
                request_sha256="4" * 64,
            )

            result = Harness(
                planner=planner,
                perception=ActivePerception(
                    scout,
                    _WriteFocusView(),
                    confirmation_judge=confirmation,
                    max_hypotheses=2,
                ),
                interaction_policy=InteractionPolicy(enabled=True),
            ).run(task, root / "run")

            self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
            self.assertEqual(result.failure_stage, "perception")
            self.assertEqual(planner.tasks, [])
            self.assertEqual(len(scout.requests), 1)
            self.assertEqual(len(confirmation.requests), 1)


if __name__ == "__main__":
    unittest.main()
