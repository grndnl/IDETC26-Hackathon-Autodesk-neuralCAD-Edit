"""Public-seam tests for multi-step request decomposition and checkpointing."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.harnesses.neuralcad import EditTask, Harness
from src.harnesses.neuralcad.models import (
    CandidateDisposition,
    HarnessResult,
    HarnessStatus,
    RouteStatus,
    RouteTrial,
)
from src.harnesses.neuralcad.request_decomposition import (
    RequestDecomposition,
    RequestDecompositionRequest,
    RequestStep,
    decompose_request,
)
from src.harnesses.neuralcad.routes import Route
from src.harnesses.neuralcad.routes.geometry import source_similarity
from src.harnesses.neuralcad.trace import file_sha256

# Verbatim Public-48 requests.  Indices follow
# ``experiments/public48_strategy/status_ledger.json``.
PUBLIC48_REQUEST_18 = (
    "Let's make this part symmetric. There is a step on one of the sides of "
    "the whistle. Move the protruding surface so that it is level with the "
    "surface next to it. Delete all chamfers and radii and new ones following "
    "rules: Horizontal edges in the area where the narrow and bigger part of "
    "the whistle meet have a radius R=20mm. Other edges have R=5mm applied to "
    "them"
)
PUBLIC48_REQUEST_36 = (
    "Scale the part 10x. Add drafts of 2 degrees to all vertical surfaces, "
    "with flat bottom surface as a hinge. Add rounds R=1mm to all inner edges "
    "and R=3mm to all outer edges. Exclude edges, inner or outer, on the flat "
    "bottom surface. Add two cylinder features with D=6mm and inner hole "
    "D=3mm. Cylinders should be spaced 30mm apart and shall be placed centered "
    "with respect to the main part. They should start on the flat bottom "
    "surface level and reach all the way to the part wall on the top side"
)
PUBLIC48_REQUEST_25 = (
    "Add a 2 millimetre fillet to the edges of the scrolling wheel slot to "
    "ensure a smooth surface."
)

_CUT_CENTRES = (
    (10.0, 10.0, 10.0),
    (-10.0, 10.0, 10.0),
    (10.0, -10.0, 10.0),
)


def _write_block(path: Path) -> Path:
    cq.exporters.export(cq.Workplane("XY").box(20, 20, 20), str(path))
    return path


class _CornerCutRoute(Route):
    """Deterministic route that removes one small corner per request step."""

    name = "corner_cut"
    requires_snapshot = True

    def __init__(self, failing_steps: frozenset[int] = frozenset()) -> None:
        self.failing_steps = failing_steps
        self.observed_source_hashes: list[str] = []
        self.observed_instructions: list[str] = []

    def run_route(self, task, output_dir, observation):  # type: ignore[no-untyped-def]
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_index = task.metadata.get("request_step_index", 1)
        index = int(raw_index) if isinstance(raw_index, int) else 1
        self.observed_instructions.append(task.instruction)
        if observation is not None:
            self.observed_source_hashes.append(observation.snapshot.source_sha256)
        if index in self.failing_steps:
            return RouteTrial(
                route=self.name,
                status=RouteStatus.EMPTY,
                disposition=CandidateDisposition.NONE,
                error="deliberate step failure",
                artifact_dir=str(output_dir.resolve()),
            )
        centre = _CUT_CENTRES[(index - 1) % len(_CUT_CENTRES)]
        edited = cq.importers.importStep(str(task.step_path)).cut(
            cq.Workplane("XY").box(4, 4, 4).translate(centre)
        )
        candidate_step = output_dir / "candidate.step"
        candidate_stl = output_dir / "candidate.stl"
        cq.exporters.export(edited, str(candidate_step))
        cq.exporters.export(edited, str(candidate_stl), exportType="STL")
        result = HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.EXECUTED,
            snapshot=observation.snapshot if observation is not None else None,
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
            harness_status=result.status,
            source_similarity=source_similarity(task, output_dir, candidate_stl),
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


class _FixedDecomposer:
    """Test seam that returns a preset partition regardless of the request."""

    name = "fixed"

    def __init__(self, steps: tuple[RequestStep, ...]) -> None:
        self.steps = steps
        self.requests: list[RequestDecompositionRequest] = []

    def decompose(
        self,
        request: RequestDecompositionRequest,
    ) -> RequestDecomposition:
        self.requests.append(request)
        return RequestDecomposition(
            request_id=request.request_id,
            source_sha256=request.source_sha256,
            steps=self.steps,
            single_step=len(self.steps) == 1,
            method="model",
        )


class _RaisingDecomposer:
    name = "raising"

    def decompose(
        self,
        request: RequestDecompositionRequest,
    ) -> RequestDecomposition:
        raise RuntimeError("deliberate decomposer failure")


class DeterministicDecompositionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = _write_block(self.root / "block.step")
        self.addCleanup(self._tmp.cleanup)

    def _decompose(self, instruction: str) -> RequestDecomposition:
        return decompose_request(
            EditTask(
                request_id="request",
                instruction=instruction,
                step_path=self.source,
            )
        )

    def test_request_36_yields_at_least_four_ordered_steps(self) -> None:
        decomposition = self._decompose(PUBLIC48_REQUEST_36)

        self.assertFalse(decomposition.single_step)
        self.assertGreaterEqual(len(decomposition.steps), 4)
        self.assertEqual(
            [step.step_id for step in decomposition.steps],
            [f"R{index}" for index in range(1, len(decomposition.steps) + 1)],
        )
        self.assertTrue(decomposition.steps[0].clause.startswith("Scale the part"))
        self.assertEqual(decomposition.steps[0].operation_hint, "scale_part")
        # Every later step works on geometry the 10x scale already changed.
        for step in decomposition.steps[1:]:
            self.assertIn("R1", step.depends_on)

    def test_request_18_splits_remove_then_reapply_with_dependency(self) -> None:
        decomposition = self._decompose(PUBLIC48_REQUEST_18)

        hints = [step.operation_hint for step in decomposition.steps]
        self.assertIn("remove_edge_finish", hints)
        removal = decomposition.steps[hints.index("remove_edge_finish")]
        reapply = decomposition.steps[hints.index("apply_edge_finish")]
        self.assertEqual(removal.clause, "Delete all chamfers and radii")
        self.assertIn("R=20mm", reapply.clause)
        self.assertIn("R=5mm", reapply.clause)
        self.assertIn(removal.step_id, reapply.depends_on)
        self.assertLess(
            decomposition.steps.index(removal),
            decomposition.steps.index(reapply),
        )

    def test_single_clause_request_is_one_step(self) -> None:
        decomposition = self._decompose(PUBLIC48_REQUEST_25)

        self.assertTrue(decomposition.single_step)
        self.assertEqual(len(decomposition.steps), 1)
        self.assertEqual(decomposition.steps[0].clause, PUBLIC48_REQUEST_25)
        self.assertEqual(decomposition.method, "deterministic")

    def test_clauses_are_verbatim_slices_of_every_public48_request(self) -> None:
        try:
            from experiments.public48.cases import load_cases

            cases = load_cases()
        except Exception as error:  # noqa: BLE001 - dataset may be absent locally
            self.skipTest(f"Public-48 cases unavailable: {error}")

        multi_step = 0
        for case in cases:
            decomposition = self._decompose(case.instruction)
            normalized = " ".join(case.instruction.split()).casefold()
            with self.subTest(request=case.index):
                # No clause may contain text the requester did not write.
                for step in decomposition.steps:
                    clause = " ".join(step.clause.split()).casefold()
                    self.assertIn(clause, normalized)
                # The clauses jointly reproduce the whole request.
                self.assertTrue(decomposition.covers(case.instruction))
                # Dependencies never point forward.
                seen: set[str] = set()
                for step in decomposition.steps:
                    self.assertTrue(set(step.depends_on) <= seen)
                    seen.add(step.step_id)
            if not decomposition.single_step:
                multi_step += 1
        self.assertEqual(len(cases), 48)
        self.assertGreaterEqual(multi_step, 10)

    def test_model_partition_that_invents_text_falls_back(self) -> None:
        invented = _FixedDecomposer(
            (
                RequestStep(
                    step_id="R1",
                    clause="Scale the part 10x.",
                    rationale="traceable",
                ),
                RequestStep(
                    step_id="R2",
                    clause="Also polish the part until it shines.",
                    rationale="not in the request",
                ),
            )
        )
        decomposition = decompose_request(
            EditTask(
                request_id="request",
                instruction=PUBLIC48_REQUEST_36,
                step_path=self.source,
            ),
            interpreter=invented,
        )

        self.assertEqual(decomposition.method, "deterministic")
        self.assertTrue(decomposition.covers(PUBLIC48_REQUEST_36))
        self.assertEqual(len(invented.requests), 1)

    def test_traceable_model_partition_is_accepted(self) -> None:
        head, tail = PUBLIC48_REQUEST_36.split(" Add drafts", 1)
        faithful = _FixedDecomposer(
            (
                RequestStep(step_id="R1", clause=head, rationale="first clause"),
                RequestStep(
                    step_id="R2",
                    clause="Add drafts" + tail,
                    depends_on=("R1",),
                    rationale="rest of the request",
                ),
            )
        )
        decomposition = decompose_request(
            EditTask(
                request_id="request",
                instruction=PUBLIC48_REQUEST_36,
                step_path=self.source,
            ),
            interpreter=faithful,
        )

        self.assertEqual(decomposition.method, "model")
        self.assertEqual(len(decomposition.steps), 2)
        self.assertTrue(decomposition.covers(PUBLIC48_REQUEST_36))

    def test_failing_decomposer_falls_back_to_deterministic(self) -> None:
        decomposition = decompose_request(
            EditTask(
                request_id="request",
                instruction=PUBLIC48_REQUEST_36,
                step_path=self.source,
            ),
            interpreter=_RaisingDecomposer(),
        )

        self.assertEqual(decomposition.method, "deterministic")

    def test_decomposition_rejects_a_forward_dependency(self) -> None:
        with self.assertRaises(ValueError):
            RequestDecomposition(
                request_id="request",
                source_sha256="0" * 64,
                steps=(
                    RequestStep(
                        step_id="R1",
                        clause="Cut the corner.",
                        depends_on=("R2",),
                        rationale="forward",
                    ),
                    RequestStep(
                        step_id="R2",
                        clause="Cut the other corner.",
                        rationale="second",
                    ),
                ),
                single_step=False,
                method="model",
            )


class SequentialExecutionTest(unittest.TestCase):
    """Multi-step execution, re-observation, and PARTIAL checkpoint publication."""

    two_step_request = (
        "Cut the front corner of the block. Then cut the back corner of the block."
    )

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = _write_block(self.root / "block.step")
        self.addCleanup(self._tmp.cleanup)

    def _task(self, instruction: str) -> EditTask:
        return EditTask(
            request_id="request",
            instruction=instruction,
            step_path=self.source,
            metadata={"no_observation_cache": True},
        )

    def _harness(self, route: _CornerCutRoute, *, decompose: bool) -> Harness:
        return Harness(routes=[route], decompose_requests=decompose)

    def test_two_step_request_re_observes_between_steps(self) -> None:
        route = _CornerCutRoute()
        result = self._harness(route, decompose=True).run(
            self._task(self.two_step_request),
            self.root / "run",
        )

        execution = json.loads(
            (self.root / "run" / "request_steps.json").read_text(encoding="utf-8")
        )
        outcomes = execution["outcomes"]
        self.assertEqual(len(outcomes), 2)
        self.assertEqual([item["status"] for item in outcomes], ["satisfied"] * 2)
        # Step 2 grounds against the geometry step 1 published, not the source.
        self.assertEqual(outcomes[0]["input_sha256"], file_sha256(self.source))
        self.assertEqual(outcomes[1]["input_sha256"], outcomes[0]["output_sha256"])
        self.assertNotEqual(outcomes[0]["input_sha256"], outcomes[0]["output_sha256"])
        # The snapshot each step observed is bound to its own source hash.
        self.assertEqual(outcomes[0]["observation_sha256"], outcomes[0]["input_sha256"])
        self.assertEqual(outcomes[1]["observation_sha256"], outcomes[1]["input_sha256"])
        self.assertNotEqual(
            outcomes[0]["observation_sha256"], outcomes[1]["observation_sha256"]
        )
        self.assertEqual(len(set(route.observed_source_hashes)), 2)
        # Each step saw only its own clause, never the whole request.
        self.assertEqual(
            route.observed_instructions,
            [
                "Cut the front corner of the block.",
                "Then cut the back corner of the block.",
            ],
        )
        self.assertTrue(execution["complete"])
        self.assertEqual(execution["satisfied_step_ids"], ["R1", "R2"])
        self.assertEqual(
            result.candidate_disposition,
            CandidateDisposition.BEST_EFFORT,
        )
        self.assertIsNotNone(result.candidate_step)
        assert result.candidate_step is not None
        self.assertEqual(
            file_sha256(Path(result.candidate_step)),
            outcomes[1]["output_sha256"],
        )

    def test_step_two_failure_publishes_the_step_one_checkpoint_as_partial(
        self,
    ) -> None:
        route = _CornerCutRoute(failing_steps=frozenset({2}))
        result = self._harness(route, decompose=True).run(
            self._task(self.two_step_request),
            self.root / "run",
        )

        execution = json.loads(
            (self.root / "run" / "request_steps.json").read_text(encoding="utf-8")
        )
        outcomes = execution["outcomes"]
        self.assertEqual(
            [(item["step_id"], item["status"]) for item in outcomes],
            [("R1", "satisfied"), ("R2", "unsatisfied")],
        )
        self.assertEqual(execution["satisfied_step_ids"], ["R1"])
        self.assertEqual(execution["unsatisfied_step_ids"], ["R2"])
        self.assertFalse(execution["complete"])
        self.assertEqual(execution["disposition"], CandidateDisposition.PARTIAL.value)
        self.assertEqual(result.candidate_disposition, CandidateDisposition.PARTIAL)
        self.assertEqual(result.status, HarnessStatus.PARTIAL)
        # The published candidate is the geometry after step 1, not the source.
        assert result.candidate_step is not None
        published = file_sha256(Path(result.candidate_step))
        self.assertEqual(published, outcomes[0]["output_sha256"])
        self.assertNotEqual(published, file_sha256(self.source))
        self.assertIsNotNone(outcomes[1]["note"])
        # The trace states plainly which clause the checkpoint does not cover.
        unmet = json.loads(
            (self.root / "run" / "unmet_clauses.json").read_text(encoding="utf-8")
        )
        self.assertIn("Published the checkpoint after 1 of 2 request steps.", unmet)
        self.assertTrue(
            any("Then cut the back corner of the block." in line for line in unmet)
        )

    def test_first_step_failure_still_publishes_source_geometry(self) -> None:
        route = _CornerCutRoute(failing_steps=frozenset({1, 2}))
        result = self._harness(route, decompose=True).run(
            self._task(self.two_step_request),
            self.root / "run",
        )

        self.assertEqual(
            result.candidate_disposition,
            CandidateDisposition.SOURCE_FALLBACK,
        )
        assert result.candidate_step is not None
        self.assertEqual(
            file_sha256(Path(result.candidate_step)),
            file_sha256(self.source),
        )

    def test_decomposition_records_the_partition_in_the_trace(self) -> None:
        route = _CornerCutRoute()
        self._harness(route, decompose=True).run(
            self._task(self.two_step_request),
            self.root / "run",
        )

        recorded = json.loads(
            (self.root / "run" / "request_decomposition.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(recorded["method"], "deterministic")
        self.assertFalse(recorded["single_step"])
        self.assertEqual([step["step_id"] for step in recorded["steps"]], ["R1", "R2"])
        self.assertEqual(recorded["steps"][1]["depends_on"], ["R1"])
        for step_id in ("R1", "R2"):
            self.assertTrue((self.root / "run" / "request_steps" / step_id).is_dir())


class SingleStepPathIsUnchangedTest(unittest.TestCase):
    """A single-clause request must take exactly today's code path.

    OpenCascade stamps an incrementing translator counter into every exported
    STEP file, so two runs of the *same* code never produce byte-equal
    geometry.  Identity is therefore proven two ways: the decomposed run
    delegates the whole request to the untouched entry point, and the resulting
    artifact tree and result record match once those volatile hashes and paths
    are normalised.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = _write_block(self.root / "block.step")
        self.addCleanup(self._tmp.cleanup)

    def _task(self) -> EditTask:
        return EditTask(
            request_id="request",
            instruction=PUBLIC48_REQUEST_25,
            step_path=self.source,
            metadata={"no_observation_cache": True},
        )

    def _run(self, *, decompose: bool, name: str) -> tuple[HarnessResult, Path]:
        output_dir = self.root / name
        harness = Harness(routes=[_CornerCutRoute()], decompose_requests=decompose)
        return harness.run(self._task(), output_dir), output_dir

    def test_single_clause_request_delegates_to_the_untouched_entry_point(
        self,
    ) -> None:
        harness = Harness(routes=[_CornerCutRoute()], decompose_requests=True)
        task = self._task()
        output_dir = self.root / "delegated"
        sentinel = HarnessResult(
            request_id="sentinel",
            status=HarnessStatus.OBSERVED,
            artifact_dir=str(output_dir),
        )
        calls: list[tuple[EditTask, Path]] = []

        def _record(seen_task: EditTask, seen_dir: Path) -> HarnessResult:
            calls.append((seen_task, seen_dir))
            return sentinel

        with patch.object(Harness, "_run_once", side_effect=_record):
            result = harness.run(task, output_dir)

        # One call, the original task and directory, and the result untouched.
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], task)
        self.assertEqual(calls[0][1], output_dir)
        self.assertIs(result, sentinel)
        self.assertFalse(output_dir.exists())

    def test_single_clause_run_matches_the_undecomposed_run(self) -> None:
        baseline, baseline_dir = self._run(decompose=False, name="baseline")
        decomposed, decomposed_dir = self._run(decompose=True, name="decomposed")

        self.assertEqual(baseline.status, decomposed.status)
        self.assertEqual(baseline.selected_route, decomposed.selected_route)
        self.assertEqual(baseline.selection_rule, decomposed.selection_rule)
        self.assertEqual(
            baseline.candidate_disposition,
            decomposed.candidate_disposition,
        )
        assert baseline.candidate_step is not None
        assert decomposed.candidate_step is not None
        self.assertAlmostEqual(
            _step_volume(Path(baseline.candidate_step)),
            _step_volume(Path(decomposed.candidate_step)),
            places=6,
        )
        # The artifact tree is identical, so no decomposition file is written.
        self.assertEqual(
            sorted(
                str(path.relative_to(baseline_dir)) for path in baseline_dir.rglob("*")
            ),
            sorted(
                str(path.relative_to(decomposed_dir))
                for path in decomposed_dir.rglob("*")
            ),
        )
        self.assertFalse((decomposed_dir / "request_decomposition.json").exists())
        self.assertFalse((decomposed_dir / "request_steps").exists())

    def test_result_json_is_identical_apart_from_volatile_values(self) -> None:
        _, baseline_dir = self._run(decompose=False, name="baseline")
        _, decomposed_dir = self._run(decompose=True, name="decomposed")

        def _load(directory: Path) -> str:
            text = (directory / "result.json").read_text(encoding="utf-8")
            text = text.replace(str(directory), "<run>")
            text = re.sub(r"\b[0-9a-f]{64}\b", "<sha256>", text)
            return re.sub(r'"duration_ms": \d+', '"duration_ms": <ms>', text)

        self.assertEqual(_load(baseline_dir), _load(decomposed_dir))


def _step_volume(path: Path) -> float:
    shape = cq.importers.importStep(str(path)).val()
    assert isinstance(shape, cq.Shape)
    return float(shape.Volume())


class ConstructorGuardTest(unittest.TestCase):
    def test_decomposer_requires_the_feature_flag(self) -> None:
        with self.assertRaises(ValueError):
            Harness(request_decomposer=_RaisingDecomposer())


if __name__ == "__main__":
    unittest.main()
