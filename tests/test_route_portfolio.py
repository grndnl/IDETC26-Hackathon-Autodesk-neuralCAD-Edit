"""Public-seam tests for route portfolios and never-empty publication."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad import EditTask, Harness
from src.harnesses.neuralcad.live_models import (
    MODEL_PROVIDER_ENV,
    ModelCallRecord,
)
from src.harnesses.neuralcad.models import (
    CandidateDisposition,
    EditPlan,
    EditStep,
    HarnessResult,
    HarnessStatus,
    Operation,
    PlannerMetadata,
    RouteTrial,
)
from src.harnesses.neuralcad.portfolio import (
    classify_expected_change,
    mesh_volumetric_f1,
    rank_portfolio,
    select_best,
)
from src.harnesses.neuralcad.routes import Route, RouteStatus
from src.harnesses.neuralcad.routes.passthrough import PassthroughRoute
from src.harnesses.neuralcad.routes.cross_review import (
    CrossRouteReview,
    CrossRouteReviewRequest,
    OpenAICrossRouteReviewer,
    review_request_safely,
)
from src.harnesses.neuralcad.routes.script import (
    OpenAIScriptModel,
    OpenRouterScriptModel,
    ScriptProposal,
    ScriptRequest,
    ScriptRoute,
)
from src.harnesses.neuralcad.routes.typed import TypedRoute
from src.harnesses.neuralcad.trace import file_sha256
from src.harnesses.neuralcad.observer import inspect_step

# Verbatim Public-48 request 18 and the source similarity its script route
# recorded in ``final48_merged/cases/18-F332D3FXML85WLR2-1770208398-300075``.
# The run artifacts are gitignored, so the two measured values are frozen here.
PUBLIC48_REQUEST_18 = (
    "Let's make this part symmetric. There is a step on one of the sides of "
    "the whistle. Move the protruding surface so that it is level with the "
    "surface next to it. Delete all chamfers and radii and new ones following "
    "rules: Horizontal edges in the area where the narrow and bigger part of "
    "the whistle meet have a radius R=20mm. Other edges have R=5mm applied to "
    "them"
)
PUBLIC48_CASE_18_SCRIPT_SIMILARITY = 0.30023474746496936


class _RaisingRoute(Route):
    name = "raising"

    def run_route(self, task, output_dir, observation):  # type: ignore[no-untyped-def]
        del task, output_dir, observation
        raise RuntimeError("deliberate route failure")


class _CopyRoute(Route):
    name = "copy"
    requires_snapshot = True

    def run_route(self, task, output_dir, observation):  # type: ignore[no-untyped-def]
        output_dir.mkdir(parents=True, exist_ok=False)
        candidate_step = output_dir / "candidate.step"
        candidate_stl = output_dir / "candidate.stl"
        shutil.copyfile(task.step_path, candidate_step)
        cq.exporters.export(
            cq.importers.importStep(str(candidate_step)),
            str(candidate_stl),
            exportType="STL",
        )
        result = HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.EXECUTED,
            snapshot=observation.snapshot,
            candidate_disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(candidate_step),
            candidate_stl=str(candidate_stl),
            artifact_dir=str(output_dir.resolve()),
        )
        return RouteTrial(
            route=self.name,
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(candidate_step),
            candidate_stl=str(candidate_stl),
            candidate_sha256=file_sha256(candidate_step),
            source_similarity=1.0,
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


class _StepOnlyRoute(Route):
    name = "step_only"

    def run_route(self, task, output_dir, observation):  # type: ignore[no-untyped-def]
        del observation
        output_dir.mkdir(parents=True, exist_ok=False)
        candidate_step = output_dir / "candidate.step"
        shutil.copyfile(task.step_path, candidate_step)
        result = HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.EXECUTED,
            candidate_disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(candidate_step),
            artifact_dir=str(output_dir.resolve()),
        )
        return RouteTrial(
            route=self.name,
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(candidate_step),
            candidate_sha256=file_sha256(candidate_step),
            source_similarity=1.0,
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


class _CoordinatedRoute(Route):
    requires_snapshot = True

    def __init__(
        self,
        name: str,
        barrier: threading.Barrier,
        completion_order: list[str],
        *,
        delay_seconds: float,
    ) -> None:
        self.name = name
        self.barrier = barrier
        self.completion_order = completion_order
        self.delay_seconds = delay_seconds

    def run_route(self, task, output_dir, observation):  # type: ignore[no-untyped-def]
        del task
        if observation is None:
            raise AssertionError("A shared observation is required")
        self.barrier.wait(timeout=2.0)
        time.sleep(self.delay_seconds)
        self.completion_order.append(self.name)
        return RouteTrial(
            route=self.name,
            status=RouteStatus.EMPTY,
            disposition=CandidateDisposition.NONE,
            artifact_dir=str(output_dir.resolve()),
        )


class _ThrowingCrossReviewer:
    name = "throwing-cross-reviewer"

    def __init__(self) -> None:
        self.requests: list[CrossRouteReviewRequest] = []

    def review(self, request: CrossRouteReviewRequest):  # type: ignore[no-untyped-def]
        self.requests.append(request)
        raise RuntimeError("deliberate reviewer failure")

    def drain_call_records(self) -> tuple[object, ...]:
        return ()


class _ScriptedCrossReviewer:
    name = "scripted-cross-reviewer"

    def __init__(self, response: CrossRouteReview) -> None:
        self.response = response
        self.requests: list[CrossRouteReviewRequest] = []

    def review(self, request: CrossRouteReviewRequest) -> CrossRouteReview:
        self.requests.append(request)
        return self.response

    def drain_call_records(self) -> tuple[object, ...]:
        return ()


class _SimplePlanner:
    name = "simple-planner"
    metadata = PlannerMetadata(model="deterministic-test")

    def propose(self, task, snapshot, feedback):  # type: ignore[no-untyped-def]
        del task, feedback
        return EditPlan(
            source_sha256=snapshot.source_sha256,
            summary="Exercise the preflight boundary.",
            steps=(
                EditStep(
                    step_id="S1",
                    operation=Operation.SCALE,
                    parameters={"factor": 1.01},
                ),
            ),
            success_criteria=("The helper boundary is reached.",),
        )


class _RepairingScriptModel:
    name = "repairing-script-model"

    def __init__(self) -> None:
        self.requests: list[ScriptRequest] = []

    def propose(self, request: ScriptRequest) -> ScriptProposal:
        self.requests.append(request)
        if len(self.requests) == 1:
            return ScriptProposal(script='raise RuntimeError("broken script")')
        return ScriptProposal(
            script=(
                "import cadquery as cq\nresult = cq.importers.importStep(SOURCE_STEP)\n"
            )
        )

    def drain_call_records(self) -> tuple[object, ...]:
        return ()


class _FailingScriptModel:
    name = "failing-script-model"

    def __init__(self) -> None:
        self.requests: list[ScriptRequest] = []

    def propose(self, request: ScriptRequest) -> ScriptProposal:
        self.requests.append(request)
        return ScriptProposal(script='raise RuntimeError("still broken")')

    def drain_call_records(self) -> tuple[object, ...]:
        return ()


class _UsagePlanner:
    name = "usage-planner"
    metadata = PlannerMetadata(model="usage-test")

    def __init__(self) -> None:
        self.records: list[ModelCallRecord] = []

    def propose(self, task, snapshot, feedback):  # type: ignore[no-untyped-def]
        del task, snapshot, feedback
        self.records.append(
            ModelCallRecord(
                sequence=1,
                provider="openai",
                model="usage-test",
                purpose="planning",
                request_sha256="a" * 64,
                system_prompt="system",
                user_prompt="user",
                usage={"input_tokens": 123, "output_tokens": 45},
                duration_ms=678,
            )
        )
        return "not valid JSON"

    def drain_call_records(self) -> tuple[ModelCallRecord, ...]:
        records = tuple(self.records)
        self.records.clear()
        return records


class _FakeScriptCompletions:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def create(self, **kwargs):  # type: ignore[no-untyped-def]
        self.requests.append(kwargs)
        proposal = ScriptProposal(script="result = cq.Workplane('XY').box(1, 1, 1)")
        return SimpleNamespace(
            id="script-response",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=proposal.model_dump_json())
                )
            ],
            usage={"prompt_tokens": 321, "completion_tokens": 54},
        )


class _FakeScriptClient:
    def __init__(self) -> None:
        self.completions = _FakeScriptCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


class _FakeCrossReviewResponses:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def parse(self, **kwargs):  # type: ignore[no-untyped-def]
        self.requests.append(kwargs)
        parsed = CrossRouteReview(
            verdict="applied",
            evidence="The requested edit is visibly present in the candidate.",
        )
        return SimpleNamespace(
            id="cross-review-response",
            output_parsed=parsed,
            output_text=parsed.model_dump_json(),
            usage={"input_tokens": 222, "output_tokens": 18},
        )


class _FakeCrossReviewClient:
    def __init__(self) -> None:
        self.responses = _FakeCrossReviewResponses()


class RoutePortfolioTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="route-portfolio-test-")
        self.root = Path(self.temporary.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(10, 12, 14),
            str(self.source_step),
        )
        self.task = EditTask(
            request_id="route-portfolio",
            instruction="Keep the source geometry.",
            step_path=self.source_step,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_route_error_does_not_prevent_passthrough_publication(self) -> None:
        output = self.root / "portfolio"

        result = Harness(
            routes=(_RaisingRoute(), PassthroughRoute()),
        ).run(self.task, output)

        self.assertEqual(result.selected_route, "passthrough")
        self.assertEqual(
            tuple(trial.status for trial in result.route_trials),
            (RouteStatus.ERROR, RouteStatus.PRODUCED),
        )
        self.assertIn(
            "RuntimeError: deliberate route failure", result.route_trials[0].error
        )
        self.assertEqual(
            result.candidate_disposition,
            CandidateDisposition.SOURCE_FALLBACK,
        )
        self.assertEqual(result.candidate_step, str(output / "candidate.step"))
        self.assertEqual(result.candidate_stl, str(output / "candidate.stl"))
        self.assertTrue((output / "candidate.step").is_file())
        self.assertTrue((output / "candidate.stl").is_file())
        self.assertEqual(
            (output / "candidate.step").read_bytes(),
            self.source_step.read_bytes(),
        )
        self.assertTrue((output / "portfolio.json").is_file())

    def test_cross_route_reviewer_failure_becomes_unknown_without_raising(
        self,
    ) -> None:
        reviewer = _ThrowingCrossReviewer()
        source_image = self.root / "review-source.png"
        candidate_image = self.root / "review-candidate.png"
        Image.new("RGB", (32, 32), "white").save(source_image)
        Image.new("RGB", (32, 32), "gray").save(candidate_image)
        request = CrossRouteReviewRequest(
            request_id=self.task.request_id,
            instruction=self.task.instruction,
            source_image_path=str(source_image),
            source_image_sha256=file_sha256(source_image),
            candidate_image_path=str(candidate_image),
            candidate_image_sha256=file_sha256(candidate_image),
            camera_name="target_axis_plus",
        )

        review, records = review_request_safely(
            reviewer,
            request,
            self.root / "reviewer-failure",
        )

        self.assertEqual(len(reviewer.requests), 1)
        self.assertEqual(reviewer.requests[0].instruction, self.task.instruction)
        self.assertFalse(hasattr(reviewer.requests[0], "route"))
        self.assertEqual(review.verdict, "unknown")
        self.assertIn("deliberate reviewer failure", review.evidence)
        self.assertEqual(records, ())

    def test_live_cross_route_reviewer_sends_two_images_and_records_one_call(
        self,
    ) -> None:
        source_image = self.root / "live-review-source.png"
        candidate_image = self.root / "live-review-candidate.png"
        Image.new("RGB", (32, 32), "white").save(source_image)
        Image.new("RGB", (32, 32), "gray").save(candidate_image)
        request = CrossRouteReviewRequest(
            request_id=self.task.request_id,
            instruction=self.task.instruction,
            source_image_path=str(source_image),
            source_image_sha256=file_sha256(source_image),
            candidate_image_path=str(candidate_image),
            candidate_image_sha256=file_sha256(candidate_image),
            camera_name="target_axis_plus",
        )
        client = _FakeCrossReviewClient()
        reviewer = OpenAICrossRouteReviewer("test-key", client=client)

        review = reviewer.review(request)
        records = reviewer.drain_call_records()

        self.assertEqual(review.verdict, "applied")
        self.assertEqual(len(client.responses.requests), 1)
        call = client.responses.requests[0]
        content = call["input"][0]["content"]  # type: ignore[index]
        images = [item for item in content if item["type"] == "input_image"]
        self.assertEqual(len(images), 2)
        prompt = "\n".join(
            item["text"] for item in content if item["type"] == "input_text"
        )
        self.assertIn(self.task.instruction, prompt)
        self.assertNotIn("typed_focused", prompt)
        self.assertNotIn("source_similarity", prompt)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].purpose, "cross_route_review")
        self.assertEqual(records[0].stage, "cross_route_review")
        self.assertEqual(len(records[0].image_sha256), 2)

    def test_scripted_cross_route_reviewer_is_deterministic(self) -> None:
        source_image = self.root / "scripted-review-source.png"
        candidate_image = self.root / "scripted-review-candidate.png"
        Image.new("RGB", (32, 32), "white").save(source_image)
        Image.new("RGB", (32, 32), "gray").save(candidate_image)
        request = CrossRouteReviewRequest(
            request_id=self.task.request_id,
            instruction=self.task.instruction,
            source_image_path=str(source_image),
            source_image_sha256=file_sha256(source_image),
            candidate_image_path=str(candidate_image),
            candidate_image_sha256=file_sha256(candidate_image),
            camera_name="target_axis_plus",
        )
        expected = CrossRouteReview(
            verdict="partial",
            evidence="The requested region changed, but the edit is incomplete.",
        )
        reviewer = _ScriptedCrossReviewer(expected)

        first, _ = review_request_safely(
            reviewer,
            request,
            self.root / "scripted-review-first",
        )
        second, _ = review_request_safely(
            reviewer,
            request,
            self.root / "scripted-review-second",
        )

        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(reviewer.requests, [request, request])

    def test_harness_installs_publication_floor_when_routes_omit_it(self) -> None:
        result = Harness(routes=(_RaisingRoute(),)).run(
            self.task,
            self.root / "implicit-floor",
        )

        self.assertEqual(result.selected_route, "passthrough")
        self.assertEqual(
            tuple(trial.route for trial in result.route_trials),
            ("raising", "passthrough"),
        )
        self.assertTrue(Path(result.candidate_step or "").is_file())

    def test_portfolio_publishes_every_candidate_and_full_ranking_trace(self) -> None:
        output = self.root / "published-routes"

        result = Harness(routes=(_CopyRoute(), PassthroughRoute())).run(
            self.task,
            output,
        )

        self.assertEqual(result.selected_route, "copy")
        for route in ("copy", "passthrough"):
            self.assertTrue((output / "candidates" / f"{route}.step").is_file())
            self.assertTrue((output / "candidates" / f"{route}.stl").is_file())
        trace = json.loads((output / "portfolio.json").read_text(encoding="utf-8"))
        self.assertEqual(trace["deciding_rule"], "visual_verdict")
        self.assertEqual(trace["magnitude_tiebreak_decision_count"], 0)
        self.assertEqual(len(trace["ranking"]), 2)
        winner = next(item for item in trace["ranking"] if item["winner"])
        self.assertEqual(winner["route"], "copy")
        self.assertEqual(winner["winner_decided_by"], "visual_verdict")
        self.assertEqual(winner["predicates"], {"hard_passed": 0, "hard_total": 0})
        self.assertIn("source_similarity", winner)

    def test_portfolio_tessellates_a_produced_step_without_route_stl(self) -> None:
        output = self.root / "published-step-only"

        result = Harness(routes=(_StepOnlyRoute(), PassthroughRoute())).run(
            self.task,
            output,
        )

        trial = next(item for item in result.route_trials if item.route == "step_only")
        self.assertEqual(
            trial.candidate_stl,
            str(output / "candidates" / "step_only.stl"),
        )
        self.assertTrue(Path(trial.candidate_stl).is_file())

    def test_passthrough_tessellates_when_source_stl_metadata_is_missing(self) -> None:
        output = self.root / "missing-stl"

        result = Harness(routes=(PassthroughRoute(),)).run(self.task, output)

        trial = result.route_trials[0]
        self.assertEqual(trial.status, RouteStatus.PRODUCED)
        self.assertEqual(trial.source_similarity, 1.0)
        self.assertTrue(Path(trial.candidate_step or "").is_file())
        self.assertTrue(Path(trial.candidate_stl or "").is_file())

    def test_passthrough_copies_existing_source_stl_byte_for_byte(self) -> None:
        source_stl = self.root / "source.stl"
        cq.exporters.export(
            cq.importers.importStep(str(self.source_step)),
            str(source_stl),
            exportType="STL",
        )
        task = self.task.model_copy(
            update={"metadata": {"source_stl_path": str(source_stl)}}
        )
        output = self.root / "existing-stl"

        result = Harness(routes=(PassthroughRoute(),)).run(task, output)

        self.assertEqual(result.selected_route, "passthrough")
        self.assertEqual(
            (output / "candidate.stl").read_bytes(),
            source_stl.read_bytes(),
        )

    def test_two_typed_routes_inspect_the_shared_source_once(self) -> None:
        output = self.root / "shared-observation"
        routes = (
            TypedRoute(
                name="typed_focused",
                harness=Harness(planner=None),
                requires_canonical_views=False,
            ),
            TypedRoute(
                name="typed_direct",
                harness=Harness(planner=None),
                requires_canonical_views=False,
            ),
            PassthroughRoute(),
        )

        with patch(
            "src.harnesses.neuralcad.observation.inspect_step",
            wraps=inspect_step,
        ) as inspected:
            result = Harness(routes=routes).run(self.task, output)
            repeated = Harness(routes=routes).run(
                self.task,
                self.root / "shared-observation-repeat",
            )

        self.assertEqual(inspected.call_count, 1)
        self.assertEqual(result.selected_route, "passthrough")
        self.assertEqual(repeated.selected_route, "passthrough")
        self.assertEqual(
            tuple(trial.status for trial in result.route_trials),
            (RouteStatus.EMPTY, RouteStatus.EMPTY, RouteStatus.PRODUCED),
        )

    def test_routes_overlap_and_keep_configured_order_with_one_inspection(self) -> None:
        completion_order: list[str] = []
        barrier = threading.Barrier(2)
        routes = (
            _CoordinatedRoute(
                "slow",
                barrier,
                completion_order,
                delay_seconds=0.10,
            ),
            _CoordinatedRoute(
                "fast",
                barrier,
                completion_order,
                delay_seconds=0.0,
            ),
            PassthroughRoute(),
        )
        output = self.root / "concurrent-routes"

        with patch(
            "src.harnesses.neuralcad.observation.inspect_step",
            wraps=inspect_step,
        ) as inspected:
            result = Harness(routes=routes).run(
                self.task.model_copy(
                    update={"metadata": {"no_observation_cache": True}}
                ),
                output,
            )

        self.assertEqual(inspected.call_count, 1)
        self.assertEqual(completion_order, ["fast", "slow"])
        self.assertEqual(
            tuple(trial.route for trial in result.route_trials),
            ("slow", "fast", "passthrough"),
        )
        trace = json.loads((output / "portfolio.json").read_text(encoding="utf-8"))
        self.assertEqual(
            tuple(trial["route"] for trial in trace["trials"]),
            ("slow", "fast", "passthrough"),
        )

    def test_unexpected_single_chain_exception_becomes_orchestration_failure(
        self,
    ) -> None:
        with patch(
            "src.harnesses.neuralcad.runner.check_plan",
            side_effect=RuntimeError("unexpected helper failure"),
        ):
            result = Harness(planner=_SimplePlanner(), max_attempts=1).run(
                self.task,
                self.root / "orchestration-failure",
            )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "orchestration")
        self.assertIn("RuntimeError: unexpected helper failure", result.error)

    def test_script_route_repairs_with_exact_subprocess_failure_evidence(self) -> None:
        colored = self.root / "colored.png"
        Image.new("RGB", (32, 32), "red").save(colored)
        task = self.task.model_copy(
            update={
                "source_views": {f"color_{index:02d}": colored for index in range(7)}
            }
        )
        model = _RepairingScriptModel()
        output = self.root / "script-repair"

        result = Harness(
            routes=(ScriptRoute(model=model), PassthroughRoute()),
        ).run(task, output)

        self.assertEqual(result.selected_route, "script")
        self.assertEqual(
            result.candidate_disposition,
            CandidateDisposition.BEST_EFFORT,
        )
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(len(model.requests[0].neutral_view_paths), 7)
        self.assertEqual(len(model.requests[0].colored_view_paths), 7)
        self.assertIn("RuntimeError: broken script", model.requests[1].feedback or "")
        script_trial = next(
            trial for trial in result.route_trials if trial.route == "script"
        )
        self.assertEqual(script_trial.attempt_count, 2)
        route_dir = output / "routes" / "script"
        for attempt in (1, 2):
            attempt_dir = route_dir / f"attempt_{attempt:02d}"
            self.assertTrue((attempt_dir / "script.py").is_file())
            self.assertTrue((attempt_dir / "stdout.txt").is_file())
            self.assertTrue((attempt_dir / "stderr.txt").is_file())
            self.assertTrue((attempt_dir / "traceback.txt").is_file())
        self.assertFalse((route_dir / "attempt_03").exists())
        self.assertTrue((output / "candidate.step").is_file())
        self.assertTrue((output / "candidate.stl").is_file())

    def test_script_route_keeps_three_attempts_for_execution_failures(self) -> None:
        colored = self.root / "failed-colored.png"
        Image.new("RGB", (32, 32), "red").save(colored)
        task = self.task.model_copy(
            update={
                "source_views": {f"color_{index:02d}": colored for index in range(7)}
            }
        )
        model = _FailingScriptModel()
        output = self.root / "script-exhausted"

        result = Harness(
            routes=(ScriptRoute(model=model), PassthroughRoute()),
        ).run(task, output)

        script_trial = next(
            trial for trial in result.route_trials if trial.route == "script"
        )
        self.assertEqual(script_trial.status, RouteStatus.EMPTY)
        self.assertEqual(script_trial.attempt_count, 3)
        self.assertEqual(len(model.requests), 3)
        for attempt in (1, 2, 3):
            self.assertTrue(
                (output / "routes" / "script" / f"attempt_{attempt:02d}").is_dir()
            )

    def test_single_chain_aggregates_recorded_model_usage(self) -> None:
        result = Harness(planner=_UsagePlanner(), max_attempts=1).run(
            self.task,
            self.root / "token-usage",
        )

        self.assertIsNotNone(result.token_usage)
        assert result.token_usage is not None
        self.assertEqual(result.token_usage.model_calls, 1)
        self.assertEqual(result.token_usage.input_tokens, 123)
        self.assertEqual(result.token_usage.output_tokens, 45)
        self.assertEqual(result.token_usage.duration_ms, 678)
        self.assertEqual(result.token_usage.errors, 0)
        self.assertIsNone(result.token_usage.cost_estimate)

    def test_magnitude_filter_uses_declared_volume_change_relative_to_source(
        self,
    ) -> None:
        snapshot = inspect_step(self.task)
        plan = EditPlan(
            source_sha256=snapshot.source_sha256,
            summary="Make a deliberately large requested change.",
            steps=(
                EditStep(
                    step_id="S1",
                    operation=Operation.TRANSLATE,
                    parameters={
                        "declared_volume_change_mm3": (
                            snapshot.summary.volume_mm3 * 0.5
                        )
                    },
                ),
            ),
            success_criteria=("The declared change is present.",),
        )
        large_result = HarnessResult(
            request_id=self.task.request_id,
            status=HarnessStatus.PLAN_READY,
            snapshot=snapshot,
            plan=plan,
            candidate_disposition=CandidateDisposition.BEST_EFFORT,
            artifact_dir=str(self.root / "large"),
        )
        large = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="b" * 64,
            source_similarity=0.40,
            artifact_dir=str(self.root / "large"),
            result=large_result,
        )
        fallback = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="c" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "fallback"),
        )

        self.assertIs(select_best((large, fallback)), large)

    def test_expected_change_band_is_derived_from_the_request_wording(self) -> None:
        """Freeze the band each measured Public-48 request text resolves to."""

        fixtures = (
            # Request 18. Its script candidate sits at 0.3002 source similarity
            # and scored 0.2926 Diff F1 against ground truth, while the
            # passthrough it was dropped for scored 0.0.
            (PUBLIC48_REQUEST_18, "large", 0.20, "make_symmetric"),
            # Request 36. A scale request is large, but a candidate that keeps
            # nothing of the source is still garbage; the floor stays positive.
            (
                "Scale the part 10x. Add drafts of 2 degrees to all vertical "
                "surfaces, with flat bottom surface as a hinge.",
                "large",
                0.20,
                "scale_whole_part",
            ),
            # Request 35. A 0.5 mm perimeter flange on a small part legitimately
            # changed 63% of the volume; its correct candidates sit at 0.3655.
            (
                "Add flange with thickness of 0,5mm and width of 2mm that starts "
                "on the flat bottom surface. Do not fill the central part. Add "
                "four mounting holes with D=0,5mm which are spaced 0,6mm from "
                "outer edges of the flange",
                "moderate",
                0.30,
                "feature_construction",
            ),
            # Request 34. R=0,2mm rounds cannot move a measurable fraction of
            # the volume, so a candidate that does is the suspect one.
            (
                "Add rounds to all edges of the part. R=0,2mm",
                "small",
                0.85,
                "edge_finish",
            ),
            # Request 14. An explicit 1 mm dimensional shift is equally small.
            (
                "Reduce overall height of Nozzle Volcano part by 1mm, reduction "
                "should be made in threaded area.",
                "small",
                0.85,
                "dimension_shift",
            ),
        )
        for text, band, floor, rule in fixtures:
            with self.subTest(band=band, rule=rule):
                expected = classify_expected_change(text)
                self.assertEqual(expected.band, band)
                self.assertEqual(expected.floor, floor)
                self.assertEqual(expected.rule, rule)
                self.assertTrue(expected.evidence)

    def test_unmatched_request_keeps_the_historical_default_floor(self) -> None:
        for text in (None, "", "   "):
            with self.subTest(text=text):
                expected = classify_expected_change(text)
                self.assertEqual(expected.band, "unclassified")
                self.assertEqual(expected.floor, 0.60)
        self.assertEqual(
            classify_expected_change("Zzz.", default_floor=0.60).floor,
            0.60,
        )

    def test_public48_request_18_large_edit_survives_the_magnitude_floor(
        self,
    ) -> None:
        """Frozen regression for the drop this filter is being fixed for.

        The recorded run
        ``experiments/public48/artifacts/final48_merged/cases/18-*/run_01`` shows
        ``drop_reason: source_similarity_below_magnitude_floor`` for the script
        route at 0.30023474746496936, and a human reviewer rejected the
        passthrough that replaced it. Scoring the two candidates post hoc gives
        Diff F1 0.2926 for the dropped script candidate and 0.0000 for the
        published passthrough.
        """

        script = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="7" * 64,
            source_similarity=PUBLIC48_CASE_18_SCRIPT_SIMILARITY,
            artifact_dir=str(self.root / "case18-script"),
        )
        passthrough = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="8" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "case18-passthrough"),
        )

        dropped = rank_portfolio((script, passthrough))
        self.assertIs(dropped.winner, passthrough)

        selection = rank_portfolio(
            (script, passthrough),
            request_text=PUBLIC48_REQUEST_18,
        )

        self.assertIs(selection.winner, script)
        self.assertEqual(selection.expected_change.band, "large")
        rationale = next(
            item for item in selection.ranking if item["route"] == "script"
        )
        self.assertTrue(rationale["retained"])
        self.assertIsNone(rationale["drop_reason"])
        self.assertEqual(rationale["magnitude_floor"], 0.20)
        self.assertEqual(
            rationale["expected_change"],
            {
                "band": "large",
                "floor": 0.20,
                "rule": "make_symmetric",
                "evidence": "make this part symmetr",
                "plan_declares_large_magnitude": False,
            },
        )

    def test_scale_runaway_is_dropped_even_in_the_large_band(self) -> None:
        runaway = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="9" * 64,
            source_similarity=0.002,
            artifact_dir=str(self.root / "scale-runaway"),
        )
        fallback = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="a" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "scale-fallback"),
        )
        request = (
            "Scale the part 10x. Add rounds R=1mm to all inner edges and R=3mm "
            "to all outer edges."
        )

        selection = rank_portfolio((runaway, fallback), request_text=request)

        self.assertEqual(selection.expected_change.band, "large")
        self.assertIs(selection.winner, fallback)
        rationale = next(
            item for item in selection.ranking if item["route"] == "script"
        )
        self.assertFalse(rationale["retained"])
        self.assertEqual(
            rationale["drop_reason"],
            "source_similarity_below_magnitude_floor",
        )
        self.assertEqual(rationale["magnitude_floor"], 0.20)

    def test_small_band_rejects_a_rebuild_of_an_edge_finish_request(self) -> None:
        """Frozen regression for Public-48 request 34.

        The typed_focused candidate kept only 63% of the source volume for an
        ``R=0,2mm`` all-edge rounding and won on predicates; it scored 0.0429
        Diff F1. The script candidate at 0.9707 similarity scored 0.5816.
        """

        rebuild = RouteTrial(
            route="typed_focused",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="b" * 64,
            hard_predicates_passed=0,
            obligation_executed=2,
            obligation_total=2,
            source_similarity=0.6334221004188427,
            artifact_dir=str(self.root / "case34-typed"),
        )
        plausible = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="c" * 64,
            source_similarity=0.9706946418942105,
            artifact_dir=str(self.root / "case34-script"),
        )
        passthrough = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="d" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "case34-passthrough"),
        )
        request = "Add rounds to all edges of the part. R=0,2mm"

        self.assertIs(
            rank_portfolio((rebuild, plausible, passthrough)).winner,
            rebuild,
        )

        selection = rank_portfolio(
            (rebuild, plausible, passthrough),
            request_text=request,
        )

        self.assertIs(selection.winner, plausible)
        self.assertEqual(selection.expected_change.band, "small")
        rationale = next(
            item for item in selection.ranking if item["route"] == "typed_focused"
        )
        self.assertFalse(rationale["retained"])
        self.assertEqual(rationale["magnitude_floor"], 0.85)

    def test_declared_large_magnitude_only_loosens_a_small_band_floor(self) -> None:
        snapshot = inspect_step(self.task)
        plan = EditPlan(
            source_sha256=snapshot.source_sha256,
            summary="Mirror the source solid.",
            steps=(
                EditStep(
                    step_id="S1",
                    operation=Operation.MIRROR,
                    parameters={"plane": "XY"},
                ),
            ),
            success_criteria=("The mirrored body is present.",),
        )
        result = HarnessResult(
            request_id=self.task.request_id,
            status=HarnessStatus.PLAN_READY,
            snapshot=snapshot,
            plan=plan,
            candidate_disposition=CandidateDisposition.BEST_EFFORT,
            artifact_dir=str(self.root / "declared-large-small-band"),
        )
        declared = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="e" * 64,
            source_similarity=0.40,
            artifact_dir=str(self.root / "declared-large-small-band"),
            result=result,
        )
        fallback = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="f" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "declared-large-small-fallback"),
        )

        selection = rank_portfolio(
            (declared, fallback),
            request_text="Add rounds to all edges of the part. R=0,2mm",
        )

        self.assertEqual(selection.expected_change.band, "small")
        self.assertIs(selection.winner, declared)
        rationale = next(
            item for item in selection.ranking if item["route"] == "script"
        )
        self.assertEqual(rationale["magnitude_floor"], 0.30)
        self.assertEqual(
            rationale["expected_change"],
            {
                "band": "small",
                "floor": 0.85,
                "rule": "edge_finish",
                "evidence": "rounds",
                "plan_declares_large_magnitude": True,
            },
        )

    def test_magnitude_filter_rejects_undeclared_runaway_candidate(self) -> None:
        runaway = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="d" * 64,
            source_similarity=0.59,
            artifact_dir=str(self.root / "runaway"),
        )
        fallback = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="e" * 64,
            source_similarity=1.0,
            artifact_dir=str(self.root / "fallback-filter"),
        )

        self.assertIs(select_best((runaway, fallback)), fallback)

    def test_visual_verdict_is_the_primary_ranking_discriminator(self) -> None:
        applied = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="f" * 64,
            hard_predicates_passed=0,
            source_similarity=0.95,
            visual_verdict="applied",
            visual_evidence="The requested change is visibly present.",
            artifact_dir=str(self.root / "applied"),
        )
        absent = RouteTrial(
            route="typed_focused",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.CERTIFIED,
            candidate_step=str(self.source_step),
            candidate_sha256="0" * 64,
            hard_predicates_passed=10,
            source_similarity=0.90,
            visual_verdict="absent",
            visual_evidence="The requested change is not visible.",
            artifact_dir=str(self.root / "absent"),
        )

        self.assertIs(select_best((absent, applied)), applied)

    def test_magnitude_tiebreak_prefers_more_change_and_labels_the_decision(
        self,
    ) -> None:
        script = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="1" * 64,
            obligation_total=2,
            obligation_executed=1,
            source_similarity=0.80,
            visual_verdict="unknown",
            artifact_dir=str(self.root / "magnitude-script"),
        )
        typed = RouteTrial(
            route="typed_focused",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.BEST_EFFORT,
            candidate_step=str(self.source_step),
            candidate_sha256="2" * 64,
            obligation_total=2,
            obligation_executed=1,
            source_similarity=0.95,
            visual_verdict="unknown",
            artifact_dir=str(self.root / "magnitude-typed"),
        )

        selection = rank_portfolio((typed, script))

        self.assertIs(selection.winner, script)
        self.assertEqual(selection.deciding_rule, "magnitude_tiebreak")
        script_rationale = next(
            item for item in selection.ranking if item["route"] == "script"
        )
        self.assertEqual(script_rationale["verdict"], "unknown")
        self.assertEqual(script_rationale["disposition"], "best_effort")
        self.assertEqual(
            script_rationale["predicates"],
            {"hard_passed": 0, "hard_total": 0},
        )
        self.assertEqual(script_rationale["source_similarity"], 0.80)
        self.assertEqual(script_rationale["winner_decided_by"], "magnitude_tiebreak")

    def test_ranking_precedence_after_visual_verdict_is_strict(self) -> None:
        def trial(
            route: str,
            *,
            disposition: CandidateDisposition = CandidateDisposition.BEST_EFFORT,
            hard_passed: int = 0,
            obligations: tuple[int, int] = (0, 0),
            similarity: float = 0.90,
        ) -> RouteTrial:
            return RouteTrial(
                route=route,
                status=RouteStatus.PRODUCED,
                disposition=disposition,
                candidate_step=str(self.source_step),
                candidate_sha256=(route[0] * 64),
                hard_predicates_passed=hard_passed,
                obligation_executed=obligations[0],
                obligation_total=obligations[1],
                source_similarity=similarity,
                visual_verdict="applied",
                artifact_dir=str(self.root / route),
            )

        certified = trial(
            "typed_direct",
            disposition=CandidateDisposition.CERTIFIED,
        )
        predicate_rich = trial("script", hard_passed=8, obligations=(2, 2))
        self.assertEqual(
            rank_portfolio((predicate_rich, certified)).deciding_rule,
            "disposition",
        )

        hard_winner = trial("script", hard_passed=2, obligations=(0, 2))
        coverage_only = trial("typed_direct", hard_passed=1, obligations=(2, 2))
        self.assertEqual(
            rank_portfolio((coverage_only, hard_winner)).winner.route,
            "script",
        )
        self.assertEqual(
            rank_portfolio((coverage_only, hard_winner)).deciding_rule,
            "predicates",
        )

        coverage_winner = trial("script", hard_passed=1, obligations=(2, 2))
        less_coverage = trial("typed_direct", hard_passed=1, obligations=(1, 2))
        self.assertEqual(
            rank_portfolio((less_coverage, coverage_winner)).winner.route,
            "script",
        )

        deterministic_tie = (
            trial("script", similarity=0.90),
            trial("typed_focused", similarity=0.90),
        )
        self.assertEqual(
            rank_portfolio(deterministic_tie).deciding_rule,
            "route_priority",
        )
        self.assertEqual(
            rank_portfolio(deterministic_tie).winner.route,
            "typed_focused",
        )

    def test_passthrough_is_ranked_as_absent_even_if_mislabeled(self) -> None:
        passthrough = RouteTrial(
            route="passthrough",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            candidate_step=str(self.source_step),
            candidate_sha256="3" * 64,
            source_similarity=1.0,
            visual_verdict="applied",
            artifact_dir=str(self.root / "mislabeled-passthrough"),
        )
        partial = RouteTrial(
            route="script",
            status=RouteStatus.PRODUCED,
            disposition=CandidateDisposition.PARTIAL,
            candidate_step=str(self.source_step),
            candidate_sha256="4" * 64,
            source_similarity=0.90,
            visual_verdict="partial",
            artifact_dir=str(self.root / "partial-edit"),
        )

        selection = rank_portfolio((passthrough, partial))

        self.assertIs(selection.winner, partial)
        passthrough_trace = next(
            item for item in selection.ranking if item["route"] == "passthrough"
        )
        self.assertEqual(passthrough_trace["verdict"], "absent")

    def test_reviewed_public48_condition_is_registered_separately(self) -> None:
        from experiments.public48.conditions import (
            COLOR_VIEW_CONDITIONS,
            CONDITIONS,
            LIVE_MODEL_CONDITIONS,
        )

        self.assertIn("portfolio_full", CONDITIONS)
        self.assertIn("portfolio_normalized", CONDITIONS)
        self.assertIn("portfolio_full_reviewed", CONDITIONS)
        self.assertIn("portfolio_normalized", LIVE_MODEL_CONDITIONS)
        self.assertIn("portfolio_full_reviewed", LIVE_MODEL_CONDITIONS)
        self.assertIn("portfolio_normalized", COLOR_VIEW_CONDITIONS)
        self.assertIn("portfolio_full_reviewed", COLOR_VIEW_CONDITIONS)

    def test_script_live_adapters_record_uniform_secret_free_evidence(self) -> None:
        image = self.root / "adapter-view.png"
        Image.new("RGB", (32, 32), "blue").save(image)
        request = ScriptRequest(
            request_id="adapter-evidence",
            instruction="Add a small box.",
            source_step=str(self.source_step),
            source_sha256=file_sha256(self.source_step),
            compact_inventory={"solid_groups": []},
            neutral_view_paths=(str(image),) * 7,
            colored_view_paths=(str(image),) * 7,
            attempt=1,
        )
        openai_client = _FakeScriptClient()
        openai_model = OpenAIScriptModel(
            "openai-secret",
            client=openai_client,
        )
        router_env = self.root / "openrouter.env"
        router_env.write_text("OPENROUTER_API_KEY=router-secret\n", encoding="utf-8")
        router_client = _FakeScriptClient()
        router_model = OpenRouterScriptModel.from_env(
            router_env,
            model="anthropic/claude-sonnet-4.5",
            client=router_client,
        )

        for model, provider in (
            (openai_model, "openai"),
            (router_model, "openrouter"),
        ):
            proposal = model.propose(request)
            records = model.drain_call_records()
            self.assertIn("result =", proposal.script)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].provider, provider)
            self.assertEqual(records[0].purpose, "script_generation")
            self.assertEqual(records[0].usage["prompt_tokens"], 321)
            serialized = records[0].model_dump_json()
            self.assertNotIn("openai-secret", serialized)
            self.assertNotIn("router-secret", serialized)

    def test_openrouter_transport_keeps_the_openai_reasoning_request(self) -> None:
        image = self.root / "provider-view.png"
        Image.new("RGB", (32, 32), "green").save(image)
        request = ScriptRequest(
            request_id="provider-switch",
            instruction="Add a small box.",
            source_step=str(self.source_step),
            source_sha256=file_sha256(self.source_step),
            compact_inventory={"solid_groups": []},
            neutral_view_paths=(str(image),) * 7,
            colored_view_paths=(str(image),) * 7,
            attempt=1,
        )
        client = _FakeScriptClient()
        with patch.dict(os.environ, {MODEL_PROVIDER_ENV: "openrouter"}):
            model = OpenAIScriptModel("router-secret", client=client)
        self.assertEqual(model.provider, "openrouter")
        # The script route moved off gpt-5.5 deliberately: on OpenRouter gpt-5.5
        # costs $5.00/M in and $30.00/M out against gpt-5.6-terra's $2.00/$12.00,
        # so the older model was 2.5x the price on the route that wins most.
        self.assertEqual(model.model, "openai/gpt-5.6-terra")

        model.propose(request)
        sent = client.completions.requests[0]
        self.assertEqual(sent["model"], "openai/gpt-5.6-terra")
        self.assertEqual(sent["reasoning_effort"], "medium")
        self.assertEqual(sent["max_completion_tokens"], 8000)
        self.assertNotIn("max_tokens", sent)

        record = model.drain_call_records()[0]
        self.assertEqual(record.provider, "openrouter")
        self.assertEqual(record.model, "openai/gpt-5.6-terra")
        self.assertNotIn("router-secret", record.model_dump_json())

    def test_path_based_volumetric_f1_matches_identical_stls(self) -> None:
        source_stl = self.root / "metric-source.stl"
        copied_stl = self.root / "metric-copy.stl"
        cq.exporters.export(
            cq.importers.importStep(str(self.source_step)),
            str(source_stl),
            exportType="STL",
        )
        copied_stl.write_bytes(source_stl.read_bytes())

        self.assertAlmostEqual(mesh_volumetric_f1(source_stl, copied_stl), 1.0)


if __name__ == "__main__":
    unittest.main()
