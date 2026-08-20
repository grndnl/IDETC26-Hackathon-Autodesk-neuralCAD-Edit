"""Wall-clock bounds for cases, provider calls, and cross-route review."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cadquery as cq
import httpx
from openai import APITimeoutError

from experiments.public48 import run_all
from experiments.public48.cases import Case
from src.harnesses.neuralcad.live_models import (
    DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_MODEL_MAX_RETRIES,
    DEFAULT_MODEL_READ_TIMEOUT_SECONDS,
    ModelCallTimeoutError,
    OpenAIPlanner,
    build_openai_client,
    model_call_timeout,
    model_max_retries,
)
from src.harnesses.neuralcad.models import (
    CandidateDisposition,
    CrossRouteVerdict,
    EditTask,
    RouteStatus,
    RouteTrial,
)
from src.harnesses.neuralcad.observer import inspect_step
from src.harnesses.neuralcad.routes.cross_review import (
    CrossRouteReviewRequest,
    review_request_safely,
    review_route_trials,
)

HANGING_REQUEST = "hang-1"
COMPLETING_REQUEST = "ok-2"
HANG_CAP_SECONDS = 120.0


def _fake_run_case(
    case: Case,
    run_dir: Path,
    condition: str,
    builder: Any,
    api_key: str | None,
    *,
    disabled_routes: frozenset[str],
    no_observation_cache: bool,
) -> dict[str, Any]:
    """Hang the first request in a signal-only busy loop; complete the second."""

    del builder, api_key, disabled_routes, no_observation_cache
    if case.request_id == HANGING_REQUEST:
        deadline = time.monotonic() + HANG_CAP_SECONDS
        while time.monotonic() < deadline:
            pass
        raise AssertionError("The hanging case outlived its wall-clock bound")
    candidate = run_dir / "candidate.step"
    candidate.write_bytes(b"synthetic candidate STEP")
    return {
        **run_all._case_fields(case),
        "condition": condition,
        "status": "executed",
        "failure_stage": None,
        "error": None,
        "causal_class": "complete",
        "candidate_disposition": "best_effort",
        "candidate_step": str(candidate),
        "candidate_stl": None,
        "model_calls": {"count": 0, "errors": 0},
        "trace_dir": str(run_dir),
    }


class _RaisingScriptCompletions:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        raise self.error


class _TimingOutReviewer:
    name = "timing-out-cross-route-reviewer"

    def __init__(self) -> None:
        self.calls = 0

    def review(self, request: CrossRouteReviewRequest) -> Any:
        self.calls += 1
        raise ModelCallTimeoutError(
            "Model call exceeded its timeout: APITimeoutError: Request timed out."
        )

    def drain_call_records(self) -> tuple[Any, ...]:
        return ()


class CaseTimeoutTest(unittest.TestCase):
    """A hung case must be killed, recorded, resumable, and never fatal."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="case-timeout-test-")
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.source_step = self.data / "source.step"
        cq.exporters.export(cq.Workplane("XY").box(4, 5, 6), str(self.source_step))
        self.source_stl_rel = "source.stl"
        cq.exporters.export(
            cq.Workplane("XY").box(4, 5, 6),
            str(self.data / self.source_stl_rel),
            exportType="STL",
        )
        self.output = self.root / "run"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _case(self, request_id: str, index: int) -> Case:
        return Case(
            request_id=request_id,
            batch="A",
            difficulty="easy",
            index=index,
            instruction="Make the requested edit.",
            source_step=self.source_step,
            source_stl_rel=self.source_stl_rel,
            gt_step=None,
            gt_stl_rel=None,
            title=f"Synthetic {request_id}",
        )

    def _run_batch(self, timeout_seconds: int) -> str:
        cases = [
            self._case(HANGING_REQUEST, 1),
            self._case(COMPLETING_REQUEST, 2),
        ]
        arguments = [
            "run_all.py",
            "--condition",
            "portfolio_full_reviewed",
            "--output-dir",
            str(self.output),
            "--skip-render-preflight",
            "--case-timeout-seconds",
            str(timeout_seconds),
        ]
        stream = io.StringIO()
        with (
            patch.object(sys, "argv", arguments),
            patch.object(run_all, "load_cases", return_value=cases),
            patch.object(run_all, "DATA", self.data),
            patch.object(run_all, "_run_case", _fake_run_case),
            patch.dict(
                run_all.CONDITIONS,
                {"portfolio_full_reviewed": lambda key, routes: object()},
            ),
            patch.object(run_all, "LIVE_MODEL_CONDITIONS", frozenset()),
            patch.object(run_all, "COLOR_VIEW_CONDITIONS", frozenset()),
            patch.object(
                run_all,
                "_git_state",
                return_value={"commit": "test", "branch": "test", "dirty": True},
            ),
            redirect_stdout(stream),
        ):
            run_all.main()
        return stream.getvalue()

    def _case_dir(self, request_id: str, index: int) -> Path:
        return self.output / "cases" / f"{index:02d}-{run_all._safe(request_id)}"

    def test_timeout_is_recorded_resumable_and_never_aborts_the_batch(self) -> None:
        self._run_batch(5)

        timed_out = json.loads(
            (self._case_dir(HANGING_REQUEST, 1) / "case_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(timed_out["status"], "failed")
        self.assertEqual(timed_out["failure_stage"], "timeout")
        self.assertEqual(timed_out["causal_class"], "timeout")
        self.assertEqual(timed_out["timeout_seconds"], 5)
        self.assertGreaterEqual(timed_out["elapsed_seconds"], 5.0)
        self.assertLess(timed_out["elapsed_seconds"], HANG_CAP_SECONDS)
        self.assertIn("wall-clock bound", timed_out["error"])

        self.assertEqual(
            timed_out["candidate_disposition"],
            CandidateDisposition.SOURCE_FALLBACK.value,
        )
        self.assertEqual(timed_out["candidate_step"], str(self.source_step.resolve()))
        self.assertEqual(
            timed_out["candidate_stl"],
            str((self.data / self.source_stl_rel).resolve()),
        )
        self.assertTrue(Path(timed_out["candidate_step"]).is_file())
        self.assertTrue(Path(timed_out["candidate_stl"]).is_file())

        completed = json.loads(
            (self._case_dir(COMPLETING_REQUEST, 2) / "case_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(completed["status"], "executed")

        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["case_count"], 2)
        self.assertEqual(summary["case_timeout_seconds"], 5)
        self.assertEqual(summary["failure_stage_counts"]["timeout"], 1)
        self.assertEqual(summary["status_counts"], {"executed": 1, "failed": 1})

    def test_existing_case_summary_resumes_without_a_second_run_directory(
        self,
    ) -> None:
        self._run_batch(5)
        first_runs = sorted(
            path.name for path in self._case_dir(HANGING_REQUEST, 1).glob("run_*")
        )
        self.assertEqual(first_runs, ["run_01"])

        started = time.monotonic()
        printed = self._run_batch(5)
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 5.0)
        lines = [
            json.loads(line) for line in printed.splitlines() if line.startswith("{")
        ]
        self.assertEqual([line["resumed"] for line in lines], [True, True])
        second_runs = sorted(
            path.name for path in self._case_dir(HANGING_REQUEST, 1).glob("run_*")
        )
        self.assertEqual(second_runs, ["run_01"])

    def test_published_candidate_survives_a_late_timeout(self) -> None:
        run_dir = self.root / "late-timeout"
        run_dir.mkdir()
        (run_dir / "candidate.step").write_bytes(b"published STEP")
        (run_dir / "candidate.stl").write_bytes(b"published STL")
        (run_dir / "portfolio.json").write_text(
            json.dumps(
                {
                    "selected_route": "script",
                    "trials": [{"route": "script", "disposition": "certified"}],
                }
            ),
            encoding="utf-8",
        )

        with patch.object(run_all, "DATA", self.data):
            record = run_all._unbounded_case_record(
                self._case(HANGING_REQUEST, 1),
                "portfolio_full_reviewed",
                run_dir,
                failure_stage="timeout",
                error="Case exceeded the 900s wall-clock bound.",
                elapsed=901.5,
                timeout_seconds=900,
            )

        self.assertEqual(record["failure_stage"], "timeout")
        self.assertEqual(record["candidate_disposition"], "certified")
        self.assertEqual(record["selected_route"], "script")
        self.assertEqual(
            record["candidate_step"],
            str((run_dir / "candidate.step").resolve()),
        )
        self.assertEqual(
            record["candidate_stl"],
            str((run_dir / "candidate.stl").resolve()),
        )


class HangWatchdogTest(unittest.TestCase):
    def test_watchdog_halves_the_case_timeout_with_a_floor(self) -> None:
        self.assertEqual(run_all._watchdog_seconds(900), 450.0)
        self.assertEqual(run_all._watchdog_seconds(120), 120.0)
        self.assertEqual(run_all._watchdog_seconds(0), 120.0)

    def test_watchdog_arms_and_cancels_around_one_case(self) -> None:
        with run_all._hang_watchdog(600.0) as armed:
            self.assertTrue(armed)
        with run_all._hang_watchdog(600.0) as armed:
            self.assertTrue(armed)


class ModelCallTimeoutTest(unittest.TestCase):
    """Provider calls carry explicit bounds and record their expiry."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="model-timeout-test-")
        self.root = Path(self.temporary.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 8, 6), str(self.source_step))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_default_bounds_are_explicit_and_environment_configurable(self) -> None:
        timeout = model_call_timeout()
        self.assertEqual(timeout.read, DEFAULT_MODEL_READ_TIMEOUT_SECONDS)
        self.assertEqual(timeout.connect, DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS)
        self.assertEqual(timeout.write, DEFAULT_MODEL_READ_TIMEOUT_SECONDS)
        self.assertEqual(timeout.pool, DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS)
        self.assertEqual(model_max_retries(), DEFAULT_MODEL_MAX_RETRIES)

        with patch.dict(
            os.environ,
            {
                "NEURALCAD_MODEL_READ_TIMEOUT_SECONDS": "45",
                "NEURALCAD_MODEL_CONNECT_TIMEOUT_SECONDS": "7",
                "NEURALCAD_MODEL_MAX_RETRIES": "0",
            },
        ):
            configured = model_call_timeout()
            self.assertEqual(configured.read, 45.0)
            self.assertEqual(configured.connect, 7.0)
            self.assertEqual(model_max_retries(), 0)

    def test_built_client_carries_bounded_timeouts_and_retries(self) -> None:
        client = build_openai_client("test-key")
        try:
            timeout = client.timeout
            self.assertIsInstance(timeout, httpx.Timeout)
            assert isinstance(timeout, httpx.Timeout)
            self.assertEqual(timeout.read, DEFAULT_MODEL_READ_TIMEOUT_SECONDS)
            self.assertEqual(timeout.connect, DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS)
            self.assertEqual(client.max_retries, DEFAULT_MODEL_MAX_RETRIES)
        finally:
            client.close()

    def test_planner_surfaces_a_provider_timeout_as_a_recorded_error(self) -> None:
        completions = _RaisingScriptCompletions(
            APITimeoutError(
                request=httpx.Request(
                    "POST",
                    "https://api.openai.com/v1/chat/completions",
                )
            )
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        task = EditTask(
            request_id="planner-timeout",
            instruction="Round one edge by 0.5 mm.",
            step_path=self.source_step,
        )
        planner = OpenAIPlanner(api_key="test", client=client)

        with self.assertRaises(ModelCallTimeoutError):
            planner.propose(task, inspect_step(task), ())

        records = planner.drain_call_records()
        self.assertEqual(len(records), 1)
        self.assertIsNotNone(records[0].error)
        self.assertIn("ModelCallTimeoutError", records[0].error or "")
        self.assertEqual(len(completions.requests), 1)
        self.assertEqual(
            completions.requests[0]["timeout"].read,
            DEFAULT_MODEL_READ_TIMEOUT_SECONDS,
        )


class CrossRouteReviewTimeoutTest(unittest.TestCase):
    """A reviewer timeout yields ``unknown`` and lets ranking continue."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="cross-review-timeout-")
        self.root = Path(self.temporary.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 12, 14), str(self.source_step))
        self.task = EditTask(
            request_id="cross-review-timeout",
            instruction="Keep the source geometry.",
            step_path=self.source_step,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _request(self) -> CrossRouteReviewRequest:
        return CrossRouteReviewRequest(
            request_id=self.task.request_id,
            instruction=self.task.instruction,
            source_image_path=str(self.root / "source.png"),
            source_image_sha256="a" * 64,
            candidate_image_path=str(self.root / "candidate.png"),
            candidate_image_sha256="b" * 64,
            camera_name="target_axis_plus",
        )

    def _trials(self) -> tuple[RouteTrial, ...]:
        candidate = self.root / "candidate.step"
        candidate.write_bytes(self.source_step.read_bytes())
        return (
            RouteTrial(
                route="script",
                status=RouteStatus.PRODUCED,
                disposition=CandidateDisposition.BEST_EFFORT,
                candidate_step=str(candidate),
                artifact_dir=str(self.root / "routes" / "script"),
            ),
            RouteTrial(
                route="passthrough",
                status=RouteStatus.PRODUCED,
                disposition=CandidateDisposition.SOURCE_FALLBACK,
                candidate_step=str(self.source_step),
                artifact_dir=str(self.root / "routes" / "passthrough"),
            ),
        )

    def test_reviewer_timeout_becomes_unknown_instead_of_raising(self) -> None:
        reviewer = _TimingOutReviewer()

        review, records = review_request_safely(
            reviewer,
            self._request(),
            self.root / "review",
        )

        self.assertEqual(review.verdict, CrossRouteVerdict.UNKNOWN)
        self.assertIn("ModelCallTimeoutError", review.evidence)
        self.assertEqual(records, ())
        self.assertEqual(reviewer.calls, 1)

    def test_ranking_continues_when_every_review_times_out(self) -> None:
        reviewer = _TimingOutReviewer()

        trials = review_route_trials(
            self.task,
            None,
            self._trials(),
            reviewer,
            self.root / "cross_route_review",
        )

        verdicts = {trial.route: trial.visual_verdict for trial in trials}
        self.assertEqual(verdicts["script"], CrossRouteVerdict.UNKNOWN)
        self.assertEqual(verdicts["passthrough"], CrossRouteVerdict.ABSENT)
        self.assertEqual(len(trials), 2)

    def test_expired_review_budget_skips_remaining_candidates(self) -> None:
        reviewer = _TimingOutReviewer()

        trials = review_route_trials(
            self.task,
            None,
            self._trials(),
            reviewer,
            self.root / "budget_review",
            deadline_seconds=0.0,
        )

        script = next(trial for trial in trials if trial.route == "script")
        self.assertEqual(script.visual_verdict, CrossRouteVerdict.UNKNOWN)
        self.assertIn("budget", script.visual_evidence or "")
        self.assertEqual(reviewer.calls, 0)


if __name__ == "__main__":
    unittest.main()
