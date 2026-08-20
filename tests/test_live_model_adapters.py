"""Interface tests for the two live-provider adapters without network calls."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cadquery as cq
from pydantic import ValidationError

from src.harnesses.neuralcad import (
    CandidateReview,
    EditTask,
    ExecutionGuardedReviewer,
    Harness,
    HarnessStatus,
    IntentDraftProposal,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    PlanDraft,
    PlannerMetadata,
    ReviewDecision,
    verify_execution_contract,
)
from src.harnesses.neuralcad.capabilities import CAPABILITY_REGISTRY
from src.harnesses.neuralcad.live_models import (
    MODEL_PROVIDER_ENV,
    OPENROUTER_BASE_URL,
    PlannerPayloadRepairError,
    _resolved_planner_schema,
    apply_model_provider,
    build_openai_client,
    load_env_value,
    load_model_provider,
    model_provider,
    provider_api_key_names,
    provider_base_url,
    provider_model_id,
    repair_and_parse_planner_payload,
)
from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    GroundedEditTask,
    GroundingRecord,
    Operation,
    SceneSnapshot,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.plan_normalization import normalize_plan_payload
from src.harnesses.neuralcad.runner import (
    _normalization_mapping,
    _parse_payload,
    _record_adapter_calls,
)
from src.harnesses.neuralcad.trace import TraceRecorder


class FakeOpenAIResponse:
    def __init__(
        self, parsed: CandidateReview | PlanDraft | IntentDraftProposal
    ) -> None:
        self.id = "openai-test-response"
        self.output_parsed = parsed
        self.output_text = self.output_parsed.model_dump_json()
        self.usage = {"input_tokens": 707, "output_tokens": 61, "total_tokens": 768}

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "output_text": self.output_text,
            "usage": self.usage,
        }


class FakeOpenAIPlannerResponse:
    def __init__(self, draft: PlanDraft | IntentDraftProposal) -> None:
        self.id = "openai-planner-test-response"
        self.choices = [
            SimpleNamespace(message=SimpleNamespace(content=draft.model_dump_json()))
        ]
        self.usage = {"prompt_tokens": 303, "completion_tokens": 87}

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
            "usage": self.usage,
        }


class FakeEmptyOpenAIPlannerResponse:
    def __init__(self) -> None:
        self.id = "openai-planner-empty-response"
        self.choices = [
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content=None),
            )
        ]
        self.usage = {"prompt_tokens": 303, "completion_tokens": 4000}

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": None},
                }
            ],
            "usage": self.usage,
        }


class FakeOpenAIPlannerCompletions:
    def __init__(self, draft: PlanDraft | IntentDraftProposal | None) -> None:
        self.draft = draft
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeOpenAIPlannerResponse:
        self.requests.append(kwargs)
        if self.draft is None:
            raise AssertionError("No planner response was configured")
        return FakeOpenAIPlannerResponse(self.draft)


class FakeLengthThenDraftCompletions:
    def __init__(self, draft: PlanDraft) -> None:
        self.draft = draft
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any):
        self.requests.append(kwargs)
        if len(self.requests) == 1:
            return FakeEmptyOpenAIPlannerResponse()
        return FakeOpenAIPlannerResponse(self.draft)


class FakeRawPlannerResponse:
    """One planner completion whose body is arbitrary model-authored text."""

    def __init__(self, body: str) -> None:
        self.id = "openai-planner-raw-response"
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=body))]
        self.usage = {"prompt_tokens": 311, "completion_tokens": 92}

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
            "usage": self.usage,
        }


class FakeRawPlannerCompletions:
    def __init__(self, body: str) -> None:
        self.body = body
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeRawPlannerResponse:
        self.requests.append(kwargs)
        return FakeRawPlannerResponse(self.body)


class FakeRawPlannerClient:
    def __init__(self, body: str) -> None:
        self.completions = FakeRawPlannerCompletions(body)
        self.chat = SimpleNamespace(completions=self.completions)


class FakeOpenAIResponses:
    def __init__(
        self, parsed: CandidateReview | PlanDraft | IntentDraftProposal
    ) -> None:
        self.parsed = parsed
        self.requests: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> FakeOpenAIResponse:
        self.requests.append(kwargs)
        return FakeOpenAIResponse(self.parsed)


class FakeOpenAIClient:
    def __init__(
        self,
        parsed: CandidateReview | PlanDraft | IntentDraftProposal | None = None,
    ) -> None:
        draft = parsed if isinstance(parsed, (PlanDraft, IntentDraftProposal)) else None
        self.completions = FakeOpenAIPlannerCompletions(draft)
        self.chat = SimpleNamespace(completions=self.completions)
        review = (
            parsed
            if isinstance(parsed, CandidateReview)
            else CandidateReview(
                decision=ReviewDecision.ACCEPT,
                summary=(
                    "The requested change is visible and unrelated geometry is preserved."
                ),
            )
        )
        self.responses = FakeOpenAIResponses(review)


class FirstEdgePlanner:
    name: str = "first-edge-test-planner"
    metadata: PlannerMetadata = PlannerMetadata(model="first-edge-test-planner")

    def propose(self, task, snapshot, feedback):
        target = next(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )
        return {
            "source_sha256": snapshot.source_sha256,
            "summary": "Round one source edge.",
            "steps": [
                {
                    "step_id": "round-1",
                    "operation": "fillet_edges",
                    "target_handles": [target],
                    "parameters": {"radius_mm": 0.5},
                }
            ],
            "invariants": ["Preserve all other geometry."],
            "success_criteria": ["One edge has a visible 0.5 mm round."],
        }


class LiveAdapterInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.source_step = self.root / "source.step"
        shape = cq.Workplane("XY").box(10.0, 8.0, 6.0)
        cq.exporters.export(shape, str(self.source_step))

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_auto_planner_schema_tracks_focused_group_cardinality(self) -> None:
        source_sha = "a" * 64
        groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=source_sha,
                member_kind="face",
                member_handles=(f"face:{index:04d}:aaaaaaaaaa",),
                compatible_operations=(Operation.OFFSET_FACE,),
                semantic_summary=f"Candidate face {index}.",
            )
            for index in range(1, 3)
        )

        def task(selected: tuple[str, ...]) -> GroundedEditTask:
            return GroundedEditTask(
                request_id="auto-schema",
                instruction="Edit the selected face.",
                step_path=self.source_step,
                grounding=GroundingRecord(
                    source_sha256=source_sha,
                    candidate_groups=groups,
                    selected_group_ids=selected,
                ),
            )

        self.assertEqual(
            _resolved_planner_schema(task(("TG01",)), "auto"),
            "plan_draft",
        )
        self.assertEqual(
            _resolved_planner_schema(task(("TG01", "TG02")), "auto"),
            "intent_draft_proposal",
        )

    def test_planner_retries_reasoning_only_length_response_at_low_effort(
        self,
    ) -> None:
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Round one edge.",
                "steps": [
                    {
                        "step_id": "S01",
                        "operation": "fillet_edges",
                        "target_description": "The first edge.",
                        "target_selector": {
                            "kind": "edge",
                            "rank_by": "longest",
                        },
                        "parameters": {"radius_mm": 0.5},
                        "rationale": "Use the longest edge.",
                    }
                ],
                "constraints": ["Preserve unrelated geometry."],
                "success_criteria": ["One rounded edge exists."],
            }
        )
        completions = FakeLengthThenDraftCompletions(draft)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions),
        )
        task = EditTask(
            request_id="planner-length-retry",
            instruction="Round one edge by 0.5 mm.",
            step_path=self.source_step,
        )

        planner = OpenAIPlanner(api_key="test", client=client)
        result = planner.propose(
            task,
            inspect_step(task),
            (),
        )

        self.assertEqual(result, draft)
        self.assertEqual(len(completions.requests), 2)
        self.assertEqual(completions.requests[0]["reasoning_effort"], "medium")
        self.assertEqual(completions.requests[1]["reasoning_effort"], "low")
        self.assertEqual(completions.requests[1]["max_completion_tokens"], 6000)
        records = planner.drain_call_records()
        self.assertEqual(len(records), 2)
        self.assertIn("reasoning-only", records[0].error or "")
        self.assertIsNone(records[1].error)

    def test_openai_planner_compiles_and_executes_platform_pattern(self) -> None:
        platform_step = self.root / "platforms.step"
        platforms = cq.Compound.makeCompound(
            [
                cq.Solid.makeBox(30.0, 4.0, 20.0),
                cq.Solid.makeBox(30.0, 4.0, 20.0, cq.Vector(40.0, 0.0, 0.0)),
            ]
        )
        cq.exporters.export(platforms, str(platform_step))
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Add repeated holes to both matching platforms.",
                "steps": [
                    {
                        "step_id": "platform-holes",
                        "operation": "pattern",
                        "target_description": "Both matching platform solids.",
                        "parameters": {
                            "pattern_kind": "through_hole_grid",
                            "target_scope": "matching_platforms",
                            "grid_shape": [3, 2],
                            "radius_mm": 1.0,
                            "margin_fraction": [0.25, 0.25],
                            "overshoot_mm": 1.0,
                        },
                        "rationale": "The editor may choose a repeated pattern.",
                    }
                ],
                "constraints": ["Preserve both platform solids."],
                "success_criteria": ["Both platforms contain repeated holes."],
                "assumptions": ["Use a three-by-two grid."],
                "uncertainties": [],
            }
        )
        client = FakeOpenAIClient(draft)
        trace_dir = self.root / "openai-planner-trace"

        result = Harness(
            planner=OpenAIPlanner(api_key="test", client=client),
            execute=True,
        ).run(
            EditTask(
                request_id="openai-platform-plan",
                instruction="Add more cylindrical holes to both platforms.",
                step_path=platform_step,
            ),
            trace_dir,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        if result.execution is None:
            self.fail("An executed result must contain execution evidence")
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["holes_per_target"], 6)
        self.assertEqual(client.completions.requests[0]["model"], "gpt-5.6-terra")
        self.assertEqual(
            client.completions.requests[0]["response_format"],
            {"type": "json_object"},
        )
        planner_prompt = client.completions.requests[0]["messages"][1]["content"]
        self.assertIn("RESPONSE JSON SCHEMA", planner_prompt)
        self.assertIn('"target_description"', planner_prompt)
        record = json.loads(
            (trace_dir / "attempt_01_planner_model_call_01.json").read_text()
        )
        self.assertEqual(record["provider"], "openai")
        self.assertEqual(record["purpose"], "planning")

    def test_openai_compact_inventory_sends_source_images_without_full_topology(
        self,
    ) -> None:
        source_view = self.root / "source.png"
        source_view.write_bytes(
            bytes.fromhex(
                "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                "0000000d49444154789c63606060f80f0001040100a50df2810000000049454e44"
                "ae426082"
            )
        )
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Round every source edge.",
                "steps": [
                    {
                        "step_id": "fillet-all",
                        "operation": "fillet_edges",
                        "target_description": "Every source edge.",
                        "parameters": {
                            "radius_mm": 0.5,
                            "edge_scope": "all_edges",
                            "constant_radius": True,
                        },
                        "rationale": "The instruction selects every edge.",
                    }
                ],
                "constraints": ["Preserve the source solid."],
                "success_criteria": ["Every edge is rounded."],
            }
        )
        client = FakeOpenAIClient(draft)
        trace_dir = self.root / "compact-image-trace"

        result = Harness(
            planner=OpenAIPlanner(
                api_key="test",
                client=client,
                inventory_mode="compact",
            )
        ).run(
            EditTask(
                request_id="compact-image-plan",
                instruction="Round every edge by 0.5 mm.",
                step_path=self.source_step,
                source_views={"iso": source_view},
            ),
            trace_dir,
        )

        self.assertEqual(result.status, HarnessStatus.PLAN_READY)
        content = client.completions.requests[0]["messages"][1]["content"]
        self.assertIsInstance(content, list)
        text = "\n".join(part["text"] for part in content if part["type"] == "text")
        images = [part for part in content if part["type"] == "image_url"]
        self.assertIn(
            '"representation":"solid_groups_with_exact_candidate_targets_v2"',
            text,
        )
        self.assertNotIn("features_without_topology_handles", text)
        self.assertEqual(len(images), 1)
        record = json.loads(
            (trace_dir / "attempt_01_planner_model_call_01.json").read_text()
        )
        self.assertEqual(record["image_paths"], [str(source_view.resolve())])

    def test_intent_draft_selects_median_button_spacing_and_executes_copies(
        self,
    ) -> None:
        button_step = self.root / "buttons.step"
        panel = cq.Solid.makeBox(120.0, 80.0, 10.0)
        horizontal = cq.Solid.makeBox(
            30.0,
            6.0,
            3.0,
            cq.Vector(10.0, 37.0, 10.0),
        )
        vertical_left = cq.Solid.makeBox(
            6.0,
            25.0,
            3.0,
            cq.Vector(80.0, 20.0, 10.0),
        )
        vertical_right = cq.Solid.makeBox(
            6.0,
            25.0,
            3.0,
            cq.Vector(92.0, 20.0, 10.0),
        )
        cq.exporters.export(
            cq.Compound.makeCompound(
                [panel, horizontal, vertical_left, vertical_right]
            ),
            str(button_step),
        )

        def variant(identifier: str, spacing: float) -> dict[str, Any]:
            return {
                "variant_id": identifier,
                "plan": {
                    "task_summary": "Copy the horizontal panel button symmetrically.",
                    "steps": [
                        {
                            "step_id": "copy-buttons",
                            "operation": "copy",
                            "target_description": "The unique horizontal panel button.",
                            "parameters": {
                                "copy_kind": "symmetric_button_pair",
                                "target_scope": "unique_horizontal_panel_button",
                                "copy_count": 2,
                                "spacing_mm": spacing,
                            },
                            "rationale": "Spacing is a bounded design-policy choice.",
                        }
                    ],
                    "constraints": ["Keep the original button."],
                    "success_criteria": [
                        "One copy is above and one is below the original."
                    ],
                    "assumptions": [f"Use {spacing:g} mm symmetric spacing."],
                },
                "assumptions": [f"Use {spacing:g} mm symmetric spacing."],
                "varied_parameters": {"spacing_mm": spacing},
            }

        proposal = IntentDraftProposal.model_validate(
            {
                "contract": {
                    "objective": "Add two copies of the existing horizontal button.",
                    "hard_constraints": ["Create exactly two copies."],
                    "invariants": ["Preserve the original button and panel."],
                    "parameters": [
                        {
                            "name": "spacing_mm",
                            "source": "design_policy",
                            "value": None,
                            "units": "mm",
                            "rationale": "The instruction says approximately equally spaced.",
                        }
                    ],
                    "free_parameters": ["spacing_mm"],
                    "route": "bounded_variants",
                },
                "variants": [
                    variant("tight", 10.0),
                    variant("medium", 15.0),
                    variant("wide", 20.0),
                ],
            }
        )
        client = FakeOpenAIClient(proposal)

        result = Harness(
            planner=OpenAIPlanner(
                api_key="test",
                client=client,
                output_schema="intent_draft_proposal",
            ),
            reviewer=OpenAIVisualReviewer(api_key="test", client=client),
            max_attempts=1,
            execute=True,
        ).run(
            EditTask(
                request_id="bounded-buttons",
                instruction=(
                    "Add two horizontal button copies, one above and one below the "
                    "existing button, approximately equally spaced."
                ),
                step_path=button_step,
            ),
            self.root / "bounded-buttons-trace",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertEqual(result.selected_variant_id, "medium")
        self.assertEqual(len(result.plan_variants), 3)
        if result.execution is None:
            self.fail("An executed result must contain execution evidence")
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["copy_count"], 2)
        self.assertEqual(applied["spacing_mm"], 15.0)
        self.assertEqual(result.execution.output_solids, 6)
        if result.plan is None:
            self.fail("An executed result must contain its compiled plan")
        checks = verify_execution_contract(result.plan, result.execution)
        self.assertTrue(all(check.passed for check in checks))
        review_content = client.responses.requests[0]["input"][0]["content"]
        review_text = "\n".join(
            part["text"] for part in review_content if part["type"] == "input_text"
        )
        self.assertIn(
            "Exact copy count, spacing, and opposite symmetric translations",
            review_text,
        )
        self.assertIn("do not reinterpret those facts from pixels", review_text)

    def test_face_extrusion_extends_axial_lever_by_explicit_distance(self) -> None:
        lever_step = self.root / "lever.step"
        body = cq.Solid.makeBox(100.0, 80.0, 60.0)
        lever = cq.Solid.makeCylinder(
            8.0,
            64.0,
            cq.Vector(50.0, 40.0, 60.0),
            cq.Vector(0.0, 0.0, 1.0),
        )
        cq.exporters.export(
            cq.Compound.makeCompound([body, lever]),
            str(lever_step),
        )
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Extend the axial lever by 25 mm.",
                "steps": [
                    {
                        "step_id": "extend-lever",
                        "operation": "boolean_add",
                        "target_description": "The axial lever protruding from the body.",
                        "parameters": {
                            "primitive": "face_extrusion",
                            "target_scope": "axial_lever_away_from_body",
                            "extension_mm": 25.0,
                        },
                        "rationale": "The extension distance is explicit.",
                    }
                ],
                "constraints": ["Preserve the lever cross-section."],
                "success_criteria": ["The lever is 25 mm longer."],
            }
        )
        client = FakeOpenAIClient(draft)

        result = Harness(
            planner=OpenAIPlanner(api_key="test", client=client),
            execute=True,
        ).run(
            EditTask(
                request_id="extend-lever",
                instruction="Prolong the lever by 25 mm.",
                step_path=lever_step,
            ),
            self.root / "lever-trace",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        if result.execution is None:
            self.fail("An executed result must contain execution evidence")
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["extension_mm"], 25.0)
        self.assertEqual(applied["axis_extent_delta_mm"], 25.0)
        self.assertEqual(result.execution.output_solids, 2)

    def test_terra_reviewer_receives_fourteen_matched_images_through_harness(
        self,
    ) -> None:
        client = FakeOpenAIClient()
        reviewer = OpenAIVisualReviewer(api_key="test", client=client)
        trace_dir = self.root / "review-trace"

        result = Harness(
            planner=FirstEdgePlanner(),
            reviewer=reviewer,
            max_attempts=1,
            execute=True,
        ).run(
            EditTask(
                request_id="terra-review",
                instruction="Round one edge by 0.5 mm.",
                step_path=self.source_step,
            ),
            trace_dir,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED)
        self.assertEqual(result.candidate_reviews[0].decision, ReviewDecision.ACCEPT)
        request = client.responses.requests[0]
        self.assertEqual(request["text_format"].__name__, "_CandidateReviewChoice")
        self.assertEqual(request["max_output_tokens"], 3200)
        self.assertNotIn(
            "details",
            json.dumps(request["text_format"].model_json_schema()),
        )
        content = request["input"][0]["content"]
        image_parts = [part for part in content if part["type"] == "input_image"]
        self.assertEqual(len(image_parts), 14)
        self.assertTrue(all(part["detail"] == "high" for part in image_parts))
        text_parts = [part["text"] for part in content if part["type"] == "input_text"]
        self.assertNotIn("0.5", "\n".join(text_parts))
        record = json.loads(
            (
                trace_dir / "review_attempt_01" / "reviewer_model_call_01.json"
            ).read_text()
        )
        self.assertEqual(record["provider"], "openai")
        self.assertEqual(len(record["image_sha256"]), 14)
        self.assertEqual(record["usage"]["total_tokens"], 768)

    def test_execution_guard_retries_partial_without_calling_visual_model(self) -> None:
        thin_step = self.root / "thin.step"
        cq.exporters.export(cq.Workplane("XY").box(10.0, 10.0, 1.0), str(thin_step))
        response = PlanDraft.model_validate(
            {
                "task_summary": "Round every source edge with a constant radius.",
                "steps": [
                    {
                        "step_id": "fillet-all",
                        "operation": "fillet_edges",
                        "target_description": "Every edge of the source solid.",
                        "parameters": {
                            "radius_mm": 1.0,
                            "edge_scope": "all_edges",
                            "constant_radius": True,
                        },
                        "rationale": "The instruction explicitly selects every edge.",
                    }
                ],
                "constraints": ["Preserve the source solid."],
                "success_criteria": ["Every edge has a 1 mm round."],
                "assumptions": [],
                "uncertainties": [],
            }
        )
        planner_client = FakeOpenAIClient(response)
        openai_client = FakeOpenAIClient()
        reviewer = ExecutionGuardedReviewer(
            OpenAIVisualReviewer(api_key="test", client=openai_client)
        )
        trace_dir = self.root / "guarded-trace"

        result = Harness(
            planner=OpenAIPlanner(api_key="test", client=planner_client),
            reviewer=reviewer,
            max_attempts=2,
            execute=True,
        ).run(
            EditTask(
                request_id="guard-partial",
                instruction="Round every edge by 1 mm.",
                step_path=thin_step,
            ),
            trace_dir,
        )

        self.assertEqual(result.status, HarnessStatus.PARTIAL)
        self.assertEqual(result.candidate_disposition.value, "partial")
        self.assertEqual(
            [review.decision for review in result.candidate_reviews],
            [ReviewDecision.RETRY, ReviewDecision.RETRY],
        )
        self.assertEqual(len(planner_client.completions.requests), 2)
        second_prompt = planner_client.completions.requests[1]["messages"][1]["content"]
        self.assertIn("partial_execution_requires_repair", second_prompt)
        self.assertEqual(openai_client.responses.requests, [])
        self.assertEqual(
            len(list(trace_dir.glob("attempt_*_planner_model_call_*.json"))), 2
        )


_FILLET_DRAFT = {
    "task_summary": "Round one edge.",
    "steps": [
        {
            "step_id": "S01",
            "operation": "fillet_edges",
            "target_description": "The first edge.",
            "target_selector": {"kind": "edge", "rank_by": "longest"},
            "parameters": {"radius_mm": 0.5},
            "rationale": "Use the longest edge.",
        }
    ],
    "constraints": ["Preserve unrelated geometry."],
    "success_criteria": ["One rounded edge exists."],
}


class ModelProviderSwitchTests(unittest.TestCase):
    """The transport switch changes the route to a model, never the model."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(10.0, 8.0, 6.0),
            str(self.source_step),
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    @staticmethod
    def _without_switch() -> Any:
        context = patch.dict(os.environ, {})
        context.start()
        os.environ.pop(MODEL_PROVIDER_ENV, None)
        return context

    def test_unset_switch_resolves_the_direct_openai_path(self) -> None:
        context = self._without_switch()
        try:
            self.assertEqual(model_provider(), "openai")
            self.assertIsNone(provider_base_url())
            self.assertEqual(
                provider_api_key_names(),
                ("GPT_API_KEY", "OPENAI_API_KEY"),
            )
            self.assertEqual(provider_model_id("gpt-5.6-terra"), "gpt-5.6-terra")
            client = build_openai_client("test-key")
            try:
                self.assertEqual(
                    str(client.base_url).rstrip("/"),
                    "https://api.openai.com/v1",
                )
            finally:
                client.close()
            planner = OpenAIPlanner(api_key="test", client=FakeOpenAIClient())
            self.assertEqual(planner.provider, "openai")
            self.assertEqual(planner.request_model, "gpt-5.6-terra")
        finally:
            context.stop()

    def test_openrouter_switch_rewrites_transport_and_id_namespace(self) -> None:
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "openrouter"}):
            self.assertEqual(model_provider(), "openrouter")
            self.assertEqual(provider_base_url(), OPENROUTER_BASE_URL)
            self.assertEqual(provider_api_key_names(), ("OPENROUTER_API_KEY",))
            self.assertEqual(
                provider_model_id("gpt-5.6-terra"),
                "openai/gpt-5.6-terra",
            )
            self.assertEqual(provider_model_id("openai/gpt-5.5"), "openai/gpt-5.5")
            self.assertEqual(
                provider_model_id("anthropic/claude-sonnet-4.5"),
                "anthropic/claude-sonnet-4.5",
            )
            client = build_openai_client("test-key")
            try:
                self.assertEqual(
                    str(client.base_url).rstrip("/"),
                    OPENROUTER_BASE_URL,
                )
            finally:
                client.close()

    def test_explicit_base_url_still_wins_over_the_switch(self) -> None:
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "openrouter"}):
            client = build_openai_client("test-key", base_url="https://example.test/v1")
            try:
                self.assertEqual(
                    str(client.base_url).rstrip("/"),
                    "https://example.test/v1",
                )
            finally:
                client.close()

    def test_openrouter_call_and_record_carry_the_wire_model_id(self) -> None:
        draft = PlanDraft.model_validate(_FILLET_DRAFT)
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "openrouter"}):
            client = FakeOpenAIClient(draft)
            planner = OpenAIPlanner(api_key="test", client=client)
            reviewer = OpenAIVisualReviewer(api_key="test", client=client)

        self.assertEqual(planner.model, "gpt-5.6-terra")
        self.assertEqual(planner.metadata.model, "gpt-5.6-terra")
        self.assertEqual(planner.request_model, "openai/gpt-5.6-terra")
        self.assertEqual(reviewer.request_model, "openai/gpt-5.6-terra")

        task = EditTask(
            request_id="provider-switch",
            instruction="Round one edge by 0.5 mm.",
            step_path=self.source_step,
        )
        planner.propose(task, inspect_step(task), ())
        self.assertEqual(
            client.completions.requests[0]["model"],
            "openai/gpt-5.6-terra",
        )
        record = planner.drain_call_records()[0]
        self.assertEqual(record.provider, "openrouter")
        self.assertEqual(record.model, "openai/gpt-5.6-terra")

    def test_env_file_supplies_the_switch_and_process_env_wins(self) -> None:
        env_file = self.root / "switch.env"
        env_file.write_text(
            "NEURALCAD_MODEL_PROVIDER=openrouter\nOPENROUTER_API_KEY=router-secret\n",
            encoding="utf-8",
        )
        context = self._without_switch()
        try:
            self.assertEqual(load_model_provider(env_file), "openrouter")
            self.assertEqual(load_model_provider(None), "openai")
            self.assertEqual(apply_model_provider(env_file), "openrouter")
            self.assertEqual(os.environ[MODEL_PROVIDER_ENV], "openrouter")
            self.assertEqual(
                load_env_value(env_file, *provider_api_key_names()),
                "router-secret",
            )
        finally:
            context.stop()
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "openai"}):
            self.assertEqual(load_model_provider(env_file), "openai")

    def test_unknown_provider_is_rejected(self) -> None:
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "azure"}):
            with self.assertRaises(ValueError):
                model_provider()


def _draft_variant(variant_id: str, *, constraints: list[str] | None = None) -> dict:
    return {
        "variant_id": variant_id,
        "plan": {
            "task_summary": "Round the selected edge.",
            "steps": [
                {
                    "step_id": "S1",
                    "operation": "fillet_edges",
                    "target_description": "One long edge of the block.",
                    "parameters": {"radius_mm": 1.0},
                    "rationale": "The request names one rounded edge.",
                }
            ],
            "constraints": (
                ["Preserve unrelated geometry."] if constraints is None else constraints
            ),
            "success_criteria": ["One edge carries a visible round."],
        },
        "assumptions": ["The near edge is the intended one."],
    }


def _contradicted_route_payload(
    *,
    variants: list[dict] | None = None,
) -> dict:
    """One proposal whose declared route contradicts its own authored fields.

    The contract states ``bounded_variants`` while naming a missing decision and
    no free parameter. ``EditContract`` rejects that pair outright, and
    ``intent_router.derive_intent_route`` reads ``concept_branches`` from the same
    fields, so the label is repairable from the contract alone. This is the shape
    the recorded public-48 planner responses failed on; none of its text, counts,
    or dimensions come from any particular request.
    """

    return {
        "contract": {
            "objective": "Round one edge of the block.",
            "hard_constraints": ["Round exactly one edge."],
            "invariants": ["Preserve every other face."],
            "parameters": [
                {
                    "name": "fillet_radius_choice",
                    "source": "design_policy",
                    "value": 1.0,
                    "units": "mm",
                    "rationale": "One of the offered radii.",
                }
            ],
            "free_parameters": [],
            "missing_decisions": ["Which of the four long edges the request means"],
            "assumptions": [],
            "route": "bounded_variants",
        },
        "variants": variants if variants is not None else [_draft_variant("V1")],
    }


class PlannerPayloadRepairTests(unittest.TestCase):
    """Repair-before-fatal at the adapter's own strict parse."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(20.0, 12.0, 6.0), str(self.source_step)
        )
        self.task = EditTask(
            request_id="planner-payload-repair",
            instruction="Round one edge of the block.",
            step_path=self.source_step,
        )
        self.snapshot = inspect_step(self.task)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_contradicted_route_label_parses_instead_of_killing_the_route(
        self,
    ) -> None:
        body = json.dumps(_contradicted_route_payload())

        with self.assertRaises(ValidationError) as rejected:
            IntentDraftProposal.model_validate_json(body)
        self.assertIn(
            "bounded-variants contract needs a free parameter", str(rejected.exception)
        )

        draft, normalizations = repair_and_parse_planner_payload(
            body,
            IntentDraftProposal,
            self.snapshot,
        )

        if not isinstance(draft, IntentDraftProposal):
            self.fail("A repaired proposal must parse as an IntentDraftProposal")
        self.assertEqual(draft.contract.route.value, "concept_branches")
        rules = [item.rule for item in normalizations]
        self.assertIn("route_from_fields", rules)
        route_repair = next(
            item for item in normalizations if item.rule == "route_from_fields"
        )
        self.assertEqual(route_repair.before, "bounded_variants")
        self.assertEqual(route_repair.after, "concept_branches")
        # Nothing was invented: the plan the model authored is carried through.
        self.assertEqual(draft.variants[0].plan.steps[0].parameters, {"radius_mm": 1.0})
        self.assertEqual(
            draft.contract.missing_decisions,
            ("Which of the four long edges the request means",),
        )

    def test_unrepairable_payload_keeps_todays_error_verbatim(self) -> None:
        body = json.dumps(
            {
                "task_summary": "Round the selected edge.",
                "steps": [
                    {
                        "step_id": "S1",
                        "operation": "fillet_edges",
                        "target_description": "One long edge of the block.",
                        "parameters": {"radius_mm": 1.0},
                        "rationale": "The request names one rounded edge.",
                    }
                ],
                "constraints": [],
                "success_criteria": ["One edge carries a visible round."],
            }
        )

        with self.assertRaises(ValidationError) as today:
            PlanDraft.model_validate_json(body)
        with self.assertRaises(ValidationError) as repaired:
            repair_and_parse_planner_payload(body, PlanDraft, self.snapshot)

        self.assertEqual(str(repaired.exception), str(today.exception))
        self.assertIn("constraints", str(repaired.exception))

    def test_repaired_but_still_invalid_payload_reports_both_failures(self) -> None:
        body = json.dumps(
            _contradicted_route_payload(variants=[_draft_variant("V1", constraints=[])])
        )

        with self.assertRaises(PlannerPayloadRepairError) as raised:
            repair_and_parse_planner_payload(body, IntentDraftProposal, self.snapshot)

        message = str(raised.exception)
        self.assertIn("route_from_fields@contract.route", message)
        self.assertIn("still does not parse", message)
        # The terminal failure and the pre-repair failure are both named.
        self.assertIn("constraints", message)
        self.assertIn("bounded-variants contract needs a free parameter", message)
        self.assertEqual(
            [item.rule for item in raised.exception.normalizations],
            ["route_from_fields", "variant_count_from_route"],
        )

    def test_a_refused_repair_is_still_published_with_the_failure(self) -> None:
        """A normalizer refusal explains why the harness could not rescue this."""

        body = json.dumps(
            {
                "task_summary": "Bore a hole through the block.",
                "steps": [
                    {
                        "step_id": "S1",
                        "operation": "bore_hole",
                        "target_description": "The top face.",
                        "parameters": {"mystery_mm": 3.0},
                        "rationale": "The request names one hole.",
                    }
                ],
                "constraints": ["Preserve unrelated geometry."],
                "success_criteria": ["A hole exists."],
            }
        )

        with self.assertRaises(PlannerPayloadRepairError) as raised:
            repair_and_parse_planner_payload(body, PlanDraft, self.snapshot)

        self.assertEqual(
            [item.rule for item in raised.exception.normalizations],
            ["operation_alias_declined"],
        )
        # The operation the model authored is left exactly as written.
        self.assertIn("bore_hole", str(raised.exception))

    def test_parse_time_repair_is_gated_by_normalize_plans(self) -> None:
        body = json.dumps(_contradicted_route_payload())

        gated = OpenAIPlanner(
            api_key="test",
            output_schema="intent_draft_proposal",
            client=FakeRawPlannerClient(body),
        )
        with self.assertRaises(ValidationError):
            gated.propose(self.task, self.snapshot, ())
        gated_record = gated.drain_call_records()[0]
        self.assertEqual(gated_record.normalizations, ())
        self.assertIn("ValidationError", gated_record.error or "")

        repairing = OpenAIPlanner(
            api_key="test",
            output_schema="intent_draft_proposal",
            normalize_plans=True,
            client=FakeRawPlannerClient(body),
        )
        draft = repairing.propose(self.task, self.snapshot, ())
        self.assertIsInstance(draft, IntentDraftProposal)
        # The two configurations are distinguishable in the recorded provenance.
        self.assertNotEqual(
            gated.metadata.model_config_sha256,
            repairing.metadata.model_config_sha256,
        )

    def test_set_normalize_plans_propagates_the_harness_setting(self) -> None:
        body = json.dumps(_contradicted_route_payload())
        planner = OpenAIPlanner(
            api_key="test",
            output_schema="intent_draft_proposal",
            client=FakeRawPlannerClient(body),
        )
        shipped_digest = planner.metadata.model_config_sha256

        planner.set_normalize_plans(True)
        self.assertNotEqual(planner.metadata.model_config_sha256, shipped_digest)
        self.assertIsInstance(
            planner.propose(self.task, self.snapshot, ()),
            IntentDraftProposal,
        )

        # Turning the setting off again restores the shipped configuration exactly,
        # so an ablation that disables normalization keeps its recorded provenance.
        planner.set_normalize_plans(False)
        self.assertEqual(planner.metadata.model_config_sha256, shipped_digest)
        planner.drain_call_records()
        with self.assertRaises(ValidationError):
            planner.propose(self.task, self.snapshot, ())

    def test_parse_time_repair_reaches_the_trace(self) -> None:
        body = json.dumps(_contradicted_route_payload())
        planner = OpenAIPlanner(
            api_key="test",
            output_schema="intent_draft_proposal",
            normalize_plans=True,
            client=FakeRawPlannerClient(body),
        )
        planner.propose(self.task, self.snapshot, ())

        # runner._record_adapter_calls is the production drain; use it verbatim so
        # the assertion is about the shipped trace, not a re-implementation.
        recorder = TraceRecorder(self.root / "trace")
        _record_adapter_calls(recorder, planner, "attempt_01_planner")

        written = json.loads(
            (recorder.output_dir / "attempt_01_planner_model_call_01.json").read_text()
        )
        rules = [item["rule"] for item in written["normalizations"]]
        self.assertIn("route_from_fields", rules)
        repair = next(
            item
            for item in written["normalizations"]
            if item["rule"] == "route_from_fields"
        )
        self.assertEqual(repair["path"], "contract.route")
        self.assertEqual(repair["before"], "bounded_variants")
        self.assertEqual(repair["after"], "concept_branches")
        self.assertTrue(repair["rationale"])
        # The literal model output stays beside the repair that was applied to it.
        self.assertEqual(written["response_text"], body)

    def test_healthy_payload_is_untouched_by_the_repair(self) -> None:
        draft = PlanDraft.model_validate(
            {
                "task_summary": "Round the selected edge.",
                "steps": [
                    {
                        "step_id": "S1",
                        "operation": "fillet_edges",
                        "target_description": "One long edge of the block.",
                        "parameters": {"radius_mm": 1.0},
                        "rationale": "The request names one rounded edge.",
                    }
                ],
                "constraints": ["Preserve unrelated geometry."],
                "success_criteria": ["One edge carries a visible round."],
            }
        )
        body = draft.model_dump_json()

        parsed, normalizations = repair_and_parse_planner_payload(
            body,
            PlanDraft,
            self.snapshot,
        )

        self.assertEqual(parsed, draft)
        self.assertEqual(normalizations, ())

    def test_adapter_and_runner_normalization_passes_compose(self) -> None:
        for label, variants in (
            ("single branch waived", [_draft_variant("V1")]),
            ("two branches", [_draft_variant("V1"), _draft_variant("V2")]),
        ):
            with self.subTest(label):
                body = json.dumps(_contradicted_route_payload(variants=variants))
                draft, first = repair_and_parse_planner_payload(
                    body,
                    IntentDraftProposal,
                    self.snapshot,
                )
                self.assertTrue(first)

                # runner.py's own second pass, called exactly as the runner calls it.
                mapping = _normalization_mapping(draft)
                second = normalize_plan_payload(
                    mapping,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )
                waive_single_branch = any(
                    item.rule == "variant_count_from_route"
                    for item in second.normalizations
                )
                reparsed = _parse_payload(
                    second.payload,
                    waive_single_branch=waive_single_branch,
                )

                self.assertEqual(second.payload, dict(mapping))
                self.assertEqual(
                    [
                        item.rule
                        for item in second.normalizations
                        if item.before != item.after
                    ],
                    [],
                )
                self.assertEqual(reparsed, draft)

    def test_the_repair_is_idempotent_over_repeated_passes(self) -> None:
        payload = _contradicted_route_payload()
        first = normalize_plan_payload(
            payload,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )
        second = normalize_plan_payload(
            first.payload,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )
        third = normalize_plan_payload(
            second.payload,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(second.payload, first.payload)
        self.assertEqual(third.payload, first.payload)
        self.assertEqual(
            [item.rule for item in second.normalizations if item.before != item.after],
            [],
        )


PUBLIC48_ARTIFACTS = Path(__file__).resolve().parents[1] / (
    "experiments/public48/artifacts"
)


def _recorded_response_body(call_path: Path) -> str | None:
    """Recover the model's own text from one recorded planner call.

    A call that ended in a parse failure carries no ``response_text``: the
    adapter records the error instead. The provider payload it also records still
    holds the body, which is what a replay needs.
    """

    record = json.loads(call_path.read_text())
    text = record.get("response_text")
    if isinstance(text, str) and text.strip():
        return text
    raw = record.get("raw_response")
    if not isinstance(raw, dict):
        return None
    for choice in raw.get("choices") or ():
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, str) and content.strip():
            return content
    return None


class RecordedPlannerPayloadReplayTests(unittest.TestCase):
    """Replay every recorded public-48 planner response through the new seam.

    The artifact tree is git-ignored, so this skips on a fresh clone. Where it is
    present it is the strongest available evidence: no synthetic payload, no live
    model call, and no ground-truth geometry.
    """

    def setUp(self) -> None:
        if not PUBLIC48_ARTIFACTS.is_dir():
            self.skipTest(f"public-48 artifacts unavailable: {PUBLIC48_ARTIFACTS}")
        self.calls = sorted(
            PUBLIC48_ARTIFACTS.glob(
                "final48_s*/cases/*/run_01/routes/*/*planner_model_call_*.json"
            )
        )
        if not self.calls:
            self.skipTest("no recorded planner calls in the public-48 artifacts")
        self._snapshots: dict[Path, SceneSnapshot] = {}

    def _snapshot(self, route_dir: Path) -> SceneSnapshot | None:
        if route_dir not in self._snapshots:
            path = next(
                (
                    candidate
                    for name in ("planning_snapshot.json", "snapshot.json")
                    if (candidate := route_dir / name).is_file()
                ),
                None,
            )
            if path is None:
                return None
            self._snapshots[route_dir] = SceneSnapshot.model_validate_json(
                path.read_text()
            )
        return self._snapshots[route_dir]

    def test_recorded_responses_are_repaired_or_keep_their_failure(self) -> None:
        repaired = 0
        for call in self.calls:
            body = _recorded_response_body(call)
            if body is None:
                continue
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            response_type = IntentDraftProposal if "contract" in payload else PlanDraft
            snapshot = self._snapshot(call.parent)
            if snapshot is None:
                continue

            try:
                today = response_type.model_validate_json(body)
            except ValidationError as exc:
                today, today_error = None, str(exc)
            else:
                today_error = ""

            with self.subTest(call=str(call.relative_to(PUBLIC48_ARTIFACTS))):
                try:
                    draft, normalizations = repair_and_parse_planner_payload(
                        body,
                        response_type,
                        snapshot,
                    )
                except (ValidationError, PlannerPayloadRepairError) as exc:
                    # A payload the repair cannot rescue keeps a failure at least
                    # as informative as today's.
                    self.assertIsNone(today, "a parsing payload must not regress")
                    self.assertIn(today_error, str(exc))
                    continue

                if today is None:
                    repaired += 1
                    self.assertTrue(
                        normalizations,
                        "a repaired payload must publish why it changed",
                    )
                else:
                    # A payload that already parses is left byte-identical, so
                    # the runner's pass is still the only one that repairs it and
                    # keeps its ``attempt_NN_normalization.json`` record.
                    self.assertEqual(draft, today)
                    self.assertEqual(normalizations, ())
                    continue

                # Where the adapter did repair, the runner's own second pass over
                # the parsed draft composes without conflict.
                mapping = _normalization_mapping(draft)
                second = normalize_plan_payload(
                    mapping,
                    snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )
                self.assertEqual(second.payload, dict(mapping))
                self.assertEqual(
                    [
                        item.rule
                        for item in second.normalizations
                        if item.before != item.after
                    ],
                    [],
                )

        self.assertGreater(
            repaired,
            0,
            "the recorded tree contains planner responses this repair rescues",
        )


if __name__ == "__main__":
    unittest.main()
