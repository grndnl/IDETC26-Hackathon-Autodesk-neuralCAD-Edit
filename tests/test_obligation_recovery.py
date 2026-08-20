"""Autonomous commitment and partial publication when a clause stays blocked.

The harness runs the Public-48 benchmark with ``InteractionPolicy(enabled=False)``.
Every question it asks under that policy is a question nobody answers, so a
route that stops to ask publishes nothing and the benchmark scores the request
0.0.  These tests pin the three behaviours that stop that from happening:

* one non-matching issue code no longer disqualifies the autonomous path, while
  a genuinely malformed ledger still fails;
* the autonomous round is reachable at ``max_attempts=1`` and costs exactly one
  extra planner call, once;
* a plan whose clauses are only *partly* blocked publishes the satisfied part.
"""

from __future__ import annotations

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
from src.harnesses.neuralcad.models import (
    CandidateDisposition,
    CheckIssue,
    CrossRouteVerdict,
    PlanDraft,
    RouteStatus,
    RouteTrial,
)
from src.harnesses.neuralcad.obligation_recovery import (
    AutonomousAttemptBudget,
    read_blocked_obligations,
    reduce_to_satisfied_obligations,
)
from src.harnesses.neuralcad.portfolio import rank_portfolio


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


def _step(
    step_id: str,
    obligation_ids: list[str],
    *,
    translation: tuple[float, float, float] = (2.0, 0.0, 0.0),
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "operation": "translate",
        "target_description": "Deterministic synthetic target.",
        "target_selector": _selector("solid", "largest_volume"),
        "parameters": {"translation_xyz_mm": list(translation)},
        "obligation_ids": obligation_ids,
        "rationale": "Exercise one public harness path.",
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


class _ScriptedPlanner:
    """Return one payload per call and retain the feedback it was given."""

    name = "obligation-recovery-scripted-planner"
    metadata = PlannerMetadata(model="obligation-recovery-scripted")

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = payloads
        self.calls = 0
        self.feedback_codes: list[tuple[str, ...]] = []

    def propose(self, task, snapshot, feedback):
        self.calls += 1
        self.feedback_codes.append(tuple(issue.code for issue in feedback))
        index = min(self.calls - 1, len(self._payloads) - 1)
        return self._payloads[index]


class _HarnessCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-oblig-recovery-")
        self.root = Path(self.temp.name)
        self.source = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(self.source))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_harness(
        self,
        label: str,
        planner: _ScriptedPlanner,
        *,
        max_attempts: int,
        execute: bool = False,
        interaction_policy: InteractionPolicy | None = None,
    ):
        task = EditTask(
            request_id=label,
            instruction="Perform both requested changes.",
            step_path=self.source,
            metadata={"require_obligation_ledger": True},
        )
        return Harness(
            planner=planner,
            max_attempts=max_attempts,
            execute=execute,
            interaction_policy=interaction_policy or InteractionPolicy(enabled=False),
        ).run(task, self.root / label)


# --------------------------------------------------------------------------- #
# Gate width
# --------------------------------------------------------------------------- #


class BlockedObligationGateTests(unittest.TestCase):
    """``read_blocked_obligations`` separates blocked clauses from bad ledgers."""

    def test_pure_blocked_obligation_is_recoverable(self) -> None:
        report = read_blocked_obligations(
            (CheckIssue(code="blocked_obligation", message="Where is the hole?"),)
        )

        self.assertTrue(report)
        self.assertEqual(report.questions, ("Where is the hole?",))
        self.assertEqual(report.structural_notes, ())

    def test_blocked_obligation_with_step_stays_recoverable(self) -> None:
        report = read_blocked_obligations(
            (
                CheckIssue(
                    code="blocked_obligation_has_step",
                    message="Blocked obligation 'O1' cannot also be claimed.",
                ),
                CheckIssue(code="blocked_obligation", message="Where is the hole?"),
            )
        )

        self.assertTrue(report)
        self.assertEqual(report.questions, ("Where is the hole?",))
        self.assertEqual(len(report.structural_notes), 1)

    def test_wiring_complaint_never_becomes_a_question(self) -> None:
        report = read_blocked_obligations(
            (
                CheckIssue(
                    code="blocked_obligation_has_step",
                    message="Blocked obligation 'O1' cannot also be claimed.",
                ),
                CheckIssue(code="blocked_obligation", message="Where is the hole?"),
            )
        )

        self.assertNotIn(
            "cannot also be claimed",
            " ".join(report.questions),
        )

    def test_invalid_ledger_codes_are_not_recoverable(self) -> None:
        for code in (
            "uncovered_obligation",
            "duplicate_obligation",
            "unknown_obligation_reference",
            "missing_obligation_ledger",
        ):
            with self.subTest(code=code):
                report = read_blocked_obligations(
                    (
                        CheckIssue(code=code, message="Malformed ledger."),
                        CheckIssue(code="blocked_obligation", message="Where?"),
                    )
                )
                self.assertFalse(report)

    def test_wiring_complaint_alone_is_not_recoverable(self) -> None:
        report = read_blocked_obligations(
            (
                CheckIssue(
                    code="blocked_obligation_has_step",
                    message="Blocked obligation 'O1' cannot also be claimed.",
                ),
            )
        )

        self.assertFalse(report)


class MixedIssueSetReachesAutonomousBranchTests(_HarnessCase):
    """A blocked clause that also carries a step keeps its second chance."""

    def test_blocked_with_step_reaches_autonomous_replan(self) -> None:
        blocked = _draft(
            [_step("S1", ["O1"]), _step("S2", ["O2"])],
            [
                _obligation(
                    "O1",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where should the new hole be centered?",
                ),
                _obligation("O2", "Move the part."),
            ],
        )
        resolved = _draft(
            [_step("S1", ["O1", "O2"])],
            [
                _obligation("O1", "Use the smallest source-feasible placement."),
                _obligation("O2", "Move the part."),
            ],
        )
        planner = _ScriptedPlanner([blocked, resolved])

        result = self.run_harness("mixed-codes", planner, max_attempts=2)

        first_issue_codes = {issue.code for issue in result.attempts[0].issues}
        self.assertIn("blocked_obligation_has_step", first_issue_codes)
        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(result.interaction_state, "autonomous")
        self.assertEqual(
            planner.feedback_codes[1],
            ("autonomous_completion_required",),
        )

    def test_invalid_ledger_gets_the_defect_not_the_autonomous_prompt(self) -> None:
        uncovered = _draft(
            [_step("S1", ["O1"])],
            [
                _obligation("O1", "Move the part."),
                _obligation("O2", "Add the requested hole."),
            ],
        )
        planner = _ScriptedPlanner([uncovered])

        result = self.run_harness("uncovered", planner, max_attempts=2)

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(result.failure_stage, "obligation")
        self.assertEqual(planner.feedback_codes[1], ("uncovered_obligation",))
        self.assertNotIn(
            "autonomous_completion_required",
            {code for codes in planner.feedback_codes for code in codes},
        )

    def test_duplicate_obligation_still_fails(self) -> None:
        duplicated = _draft(
            [_step("S1", ["O1"])],
            [
                _obligation("O1", "Move the part."),
                _obligation(
                    "O1",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where should the new hole be centered?",
                ),
            ],
        )
        planner = _ScriptedPlanner([duplicated])

        result = self.run_harness("duplicate", planner, max_attempts=1)

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(planner.calls, 1)


# --------------------------------------------------------------------------- #
# Attempt budget
# --------------------------------------------------------------------------- #


class AutonomousAttemptBudgetTests(unittest.TestCase):
    def test_a_spare_attempt_is_used_before_the_extension(self) -> None:
        budget = AutonomousAttemptBudget(3)

        self.assertTrue(budget.grant(1))
        self.assertEqual(budget.limit, 3)
        self.assertEqual(budget.rounds_granted, 0)

    def test_the_extension_is_granted_once_at_the_end_of_the_budget(self) -> None:
        budget = AutonomousAttemptBudget(1)

        self.assertTrue(budget.grant(1))
        self.assertEqual(budget.limit, 2)
        self.assertEqual(budget.rounds_granted, 1)
        self.assertFalse(budget.grant(2))
        self.assertEqual(budget.limit, 2)

    def test_the_extension_cannot_be_taken_twice(self) -> None:
        budget = AutonomousAttemptBudget(2)

        self.assertTrue(budget.grant(1))
        self.assertEqual(budget.limit, 2)
        self.assertTrue(budget.grant(2))
        self.assertEqual(budget.limit, 3)
        self.assertFalse(budget.grant(3))

    def test_no_extension_when_disabled(self) -> None:
        budget = AutonomousAttemptBudget(1, extra_rounds=0)

        self.assertFalse(budget.grant(1))
        self.assertEqual(budget.limit, 1)


class AutonomousRoundReachabilityTests(_HarnessCase):
    """The autonomous round must fire for the ``max_attempts=1`` routes."""

    def _blocked_then_resolved(self) -> tuple[dict[str, Any], dict[str, Any]]:
        blocked = _draft(
            [_step("S1", ["O2"])],
            [
                _obligation(
                    "O1",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where should the new hole be centered?",
                ),
                _obligation("O2", "Move the part."),
            ],
        )
        resolved = _draft(
            [_step("S1", ["O1", "O2"])],
            [
                _obligation("O1", "Use the smallest source-feasible placement."),
                _obligation("O2", "Move the part."),
            ],
        )
        return blocked, resolved

    def test_autonomous_round_runs_at_max_attempts_one(self) -> None:
        blocked, resolved = self._blocked_then_resolved()
        planner = _ScriptedPlanner([blocked, resolved])

        result = self.run_harness("single-attempt", planner, max_attempts=1)

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(planner.calls, 2)
        self.assertEqual(
            planner.feedback_codes[1],
            ("autonomous_completion_required",),
        )
        self.assertTrue(
            (
                self.root / "single-attempt" / "autonomous_round_attempt_01.json"
            ).is_file()
        )

    def test_only_one_extra_round_is_ever_spent(self) -> None:
        blocked, _ = self._blocked_then_resolved()
        planner = _ScriptedPlanner([blocked])

        result = self.run_harness("always-blocked", planner, max_attempts=1)

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertEqual(planner.calls, 2)

    def test_other_failure_modes_keep_the_configured_budget(self) -> None:
        """A schema defect must not inherit the autonomous extension."""

        planner = _ScriptedPlanner([{"task_summary": "malformed"}])

        for attempts in (1, 2):
            with self.subTest(max_attempts=attempts):
                planner = _ScriptedPlanner([{"task_summary": "malformed"}])
                result = self.run_harness(
                    f"schema-{attempts}",
                    planner,
                    max_attempts=attempts,
                )
                self.assertEqual(result.status, HarnessStatus.FAILED)
                self.assertEqual(planner.calls, attempts)

    def test_a_succeeding_route_spends_exactly_one_attempt(self) -> None:
        planner = _ScriptedPlanner(
            [
                _draft(
                    [_step("S1", ["O1"])],
                    [_obligation("O1", "Move the part.")],
                )
            ]
        )

        result = self.run_harness("clean", planner, max_attempts=1)

        self.assertEqual(result.status, HarnessStatus.PLAN_READY, result.error)
        self.assertEqual(planner.calls, 1)

    def test_interaction_still_wins_when_a_requester_is_available(self) -> None:
        blocked, _ = self._blocked_then_resolved()
        planner = _ScriptedPlanner([blocked])

        result = self.run_harness(
            "ask-first",
            planner,
            max_attempts=1,
            interaction_policy=InteractionPolicy(enabled=True),
        )

        self.assertEqual(result.status, HarnessStatus.CLARIFICATION_REQUIRED)
        self.assertEqual(
            result.clarification_questions,
            ("Where should the new hole be centered?",),
        )
        self.assertEqual(planner.calls, 1)


# --------------------------------------------------------------------------- #
# Partial publication
# --------------------------------------------------------------------------- #


class ReduceToSatisfiedObligationsTests(unittest.TestCase):
    def _parse(self, payload: dict[str, Any]) -> PlanDraft:
        return PlanDraft.model_validate(payload)

    def test_blocked_clauses_and_their_private_steps_are_dropped(self) -> None:
        draft = self._parse(
            _draft(
                [_step("S1", ["O1"]), _step("S2", ["O2", "O3"])],
                [
                    _obligation(
                        "O1",
                        "Place the new hole.",
                        status="blocked",
                        clarification_question="Where?",
                    ),
                    _obligation("O2", "Move the part."),
                    _obligation("O3", "Keep the bore open."),
                ],
            )
        )

        reduction = reduce_to_satisfied_obligations(draft)

        self.assertIsNotNone(reduction)
        assert reduction is not None
        self.assertEqual(reduction.dropped_obligation_ids, ("O1",))
        self.assertEqual(reduction.dropped_questions, ("Where?",))
        self.assertEqual(reduction.kept_obligation_ids, ("O2", "O3"))
        self.assertEqual(reduction.dropped_step_ids, ("S1",))
        reduced = reduction.payload
        assert isinstance(reduced, PlanDraft)
        self.assertEqual([step.step_id for step in reduced.steps], ["S2"])

    def test_a_shared_step_keeps_only_its_satisfied_clauses(self) -> None:
        draft = self._parse(
            _draft(
                [_step("S1", ["O1", "O2"])],
                [
                    _obligation(
                        "O1",
                        "Place the new hole.",
                        status="blocked",
                        clarification_question="Where?",
                    ),
                    _obligation("O2", "Move the part."),
                ],
            )
        )

        reduction = reduce_to_satisfied_obligations(draft)

        assert reduction is not None
        reduced = reduction.payload
        assert isinstance(reduced, PlanDraft)
        self.assertEqual(reduced.steps[0].obligation_ids, ("O2",))

    def test_an_all_blocked_ledger_has_nothing_to_publish(self) -> None:
        draft = self._parse(
            _draft(
                [_step("S1", ["O1"])],
                [
                    _obligation(
                        "O1",
                        "Place the new hole.",
                        status="blocked",
                        clarification_question="Where?",
                    )
                ],
            )
        )

        self.assertIsNone(reduce_to_satisfied_obligations(draft))

    def test_a_fully_satisfied_ledger_is_not_reduced(self) -> None:
        draft = self._parse(
            _draft([_step("S1", ["O1"])], [_obligation("O1", "Move the part.")])
        )

        self.assertIsNone(reduce_to_satisfied_obligations(draft))

    def test_a_ledger_whose_steps_all_serve_blocked_clauses_is_not_reduced(
        self,
    ) -> None:
        draft = self._parse(
            _draft(
                [_step("S1", ["O1"])],
                [
                    _obligation(
                        "O1",
                        "Place the new hole.",
                        status="blocked",
                        clarification_question="Where?",
                    ),
                    _obligation("O2", "Move the part."),
                ],
            )
        )

        # ``O2`` survives but nothing executes it, so the compiler would reject
        # the remainder with ``uncovered_obligation``; the reduction still hands
        # it over, and the compiler -- not this module -- says no.
        reduction = reduce_to_satisfied_obligations(draft)

        self.assertIsNone(reduction)


class PartialPublicationTests(_HarnessCase):
    """Satisfied clauses reach a candidate instead of being discarded."""

    def _always_blocked(self) -> dict[str, Any]:
        return _draft(
            [_step("S1", ["O2"])],
            [
                _obligation(
                    "O1",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where should the new hole be centered?",
                ),
                _obligation("O2", "Move the part."),
            ],
        )

    def test_partial_candidate_is_published_with_partial_disposition(self) -> None:
        planner = _ScriptedPlanner([self._always_blocked()])

        result = self.run_harness(
            "partial",
            planner,
            max_attempts=1,
            execute=True,
        )

        self.assertEqual(result.status, HarnessStatus.PARTIAL, result.error)
        self.assertEqual(
            result.candidate_disposition,
            CandidateDisposition.PARTIAL,
        )
        self.assertIsNotNone(result.execution)
        assert result.execution is not None
        self.assertTrue(Path(result.execution.output_step_path).is_file())
        self.assertIsNotNone(result.plan)
        assert result.plan is not None
        self.assertEqual(
            [item.obligation_id for item in result.plan.obligations],
            ["O2"],
        )
        self.assertEqual(
            result.clarification_questions,
            ("Where should the new hole be centered?",),
        )
        self.assertEqual(result.failure_stage, "obligation")

    def test_the_recovery_records_what_it_left_undone(self) -> None:
        planner = _ScriptedPlanner([self._always_blocked()])

        self.run_harness("partial-record", planner, max_attempts=1, execute=True)

        record = self.root / "partial-record" / "obligation_partial_recovery.json"
        self.assertTrue(record.is_file())
        payload = record.read_text(encoding="utf-8")
        self.assertIn('"dropped_obligation_ids"', payload)
        self.assertIn("O1", payload)

    def test_an_all_blocked_plan_publishes_nothing(self) -> None:
        blocked = _draft(
            [_step("S1", [])],
            [
                _obligation(
                    "O1",
                    "Place the new hole.",
                    status="blocked",
                    clarification_question="Where?",
                )
            ],
        )
        planner = _ScriptedPlanner([blocked])

        result = self.run_harness(
            "all-blocked",
            planner,
            max_attempts=1,
            execute=True,
        )

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertIsNone(result.execution)

    def test_a_route_that_recovers_never_publishes_the_partial(self) -> None:
        """A stashed partial must not displace a complete answer."""

        resolved = _draft(
            [_step("S1", ["O1", "O2"])],
            [
                _obligation("O1", "Use the smallest source-feasible placement."),
                _obligation("O2", "Move the part."),
            ],
        )
        planner = _ScriptedPlanner([self._always_blocked(), resolved])

        result = self.run_harness(
            "partial-superseded",
            planner,
            max_attempts=2,
            execute=True,
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.error)
        self.assertNotEqual(
            result.candidate_disposition,
            CandidateDisposition.PARTIAL,
        )
        assert result.plan is not None
        self.assertEqual(
            [item.obligation_id for item in result.plan.obligations],
            ["O1", "O2"],
        )

    def test_no_partial_is_published_when_execution_is_disabled(self) -> None:
        planner = _ScriptedPlanner([self._always_blocked()])

        result = self.run_harness("partial-observe", planner, max_attempts=1)

        self.assertEqual(result.status, HarnessStatus.FAILED)
        self.assertIsNone(result.execution)


# --------------------------------------------------------------------------- #
# Publication floor
# --------------------------------------------------------------------------- #


def _trial(
    route: str,
    *,
    disposition: CandidateDisposition,
    similarity: float,
    verdict: CrossRouteVerdict = CrossRouteVerdict.UNKNOWN,
) -> RouteTrial:
    return RouteTrial(
        route=route,
        status=RouteStatus.PRODUCED,
        disposition=disposition,
        candidate_step=f"/tmp/{route}.step",
        candidate_stl=f"/tmp/{route}.stl",
        source_similarity=similarity,
        visual_verdict=verdict,
        artifact_dir=f"/tmp/routes/{route}",
    )


class PartialCandidateStillFacesTheFloorTests(unittest.TestCase):
    """A partial commit is ranked against ``passthrough``, never preferred."""

    def _passthrough(self) -> RouteTrial:
        return _trial(
            "passthrough",
            disposition=CandidateDisposition.SOURCE_FALLBACK,
            similarity=1.0,
        )

    def test_a_runaway_partial_is_dropped_below_the_magnitude_floor(self) -> None:
        partial = _trial(
            "typed_focused",
            disposition=CandidateDisposition.PARTIAL,
            similarity=0.02,
        )

        selection = rank_portfolio(
            [partial, self._passthrough()],
            request_text="Round the two front edges.",
        )

        self.assertEqual(selection.winner.route, "passthrough")

    def test_a_partial_the_reviewer_calls_wrong_loses_to_passthrough(self) -> None:
        partial = _trial(
            "typed_focused",
            disposition=CandidateDisposition.PARTIAL,
            similarity=0.98,
            verdict=CrossRouteVerdict.WRONG_FEATURE,
        )

        selection = rank_portfolio(
            [partial, self._passthrough()],
            request_text="Round the two front edges.",
        )

        self.assertEqual(selection.winner.route, "passthrough")
        self.assertEqual(selection.deciding_rule, "visual_verdict")

    def test_a_plausible_partial_beats_shipping_the_source_unchanged(self) -> None:
        partial = _trial(
            "typed_focused",
            disposition=CandidateDisposition.PARTIAL,
            similarity=0.98,
        )

        selection = rank_portfolio(
            [partial, self._passthrough()],
            request_text="Round the two front edges.",
        )

        self.assertEqual(selection.winner.route, "typed_focused")
        self.assertEqual(selection.deciding_rule, "visual_verdict")

    def test_a_complete_candidate_still_outranks_a_partial(self) -> None:
        partial = _trial(
            "typed_focused",
            disposition=CandidateDisposition.PARTIAL,
            similarity=0.98,
        )
        complete = _trial(
            "script",
            disposition=CandidateDisposition.BEST_EFFORT,
            similarity=0.97,
        )

        selection = rank_portfolio(
            [partial, complete, self._passthrough()],
            request_text="Round the two front edges.",
        )

        self.assertEqual(selection.winner.route, "script")
        self.assertEqual(selection.deciding_rule, "disposition")


# --------------------------------------------------------------------------- #
# Plan-normalization propagation
# --------------------------------------------------------------------------- #


class _NormalizeAwarePlanner(_ScriptedPlanner):
    """A planner adapter that owns a strict parse of its own."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        super().__init__(payloads)
        self.normalize_plans: bool | None = None

    def set_normalize_plans(self, enabled: bool) -> None:
        self.normalize_plans = bool(enabled)


class NormalizePlansPropagationTests(unittest.TestCase):
    """The adapter's first strict parse follows the harness's own setting."""

    def _payloads(self) -> list[dict[str, Any]]:
        return [_draft([_step("S1", ["O1"])], [_obligation("O1", "Move the part.")])]

    def test_the_flag_is_propagated_when_normalization_is_on(self) -> None:
        planner = _NormalizeAwarePlanner(self._payloads())

        Harness(planner=planner, normalize_plans=True)

        self.assertIs(planner.normalize_plans, True)

    def test_the_flag_is_propagated_when_normalization_is_off(self) -> None:
        planner = _NormalizeAwarePlanner(self._payloads())

        Harness(planner=planner, normalize_plans=False)

        self.assertIs(planner.normalize_plans, False)

    def test_normalization_is_off_by_default(self) -> None:
        planner = _NormalizeAwarePlanner(self._payloads())

        Harness(planner=planner)

        self.assertIs(planner.normalize_plans, False)

    def test_a_planner_without_the_hook_is_untouched(self) -> None:
        planner = _ScriptedPlanner(self._payloads())

        Harness(planner=planner, normalize_plans=True)

        self.assertFalse(hasattr(planner, "normalize_plans"))

    def test_no_planner_is_tolerated(self) -> None:
        harness = Harness(planner=None, normalize_plans=True)

        self.assertIsNotNone(harness)


# --------------------------------------------------------------------------- #
# Perception prune propagation
# --------------------------------------------------------------------------- #


class _StubPerception:
    """Return one prepared packet without rendering anything."""

    def __init__(self, packet) -> None:
        self._packet = packet

    def perceive(self, task, snapshot, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        return self._packet


class PerceptionPruneRecordingTests(unittest.TestCase):
    """Groups the focus renderer could not show reach ``HarnessResult``.

    The signal is recorded so a ranking consumer *can* discount a candidate
    chosen over a reduced board set. Nothing rejects on it yet.
    """

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-prune-")
        self.root = Path(self.temp.name)
        self.source = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(20, 12, 8), str(self.source))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self, pruned: tuple[str, ...]):
        from PIL import Image

        from src.harnesses.neuralcad.active_perception import (
            FocusOutcome,
            FocusView,
            PerceptionPacket,
            PerceptionReport,
        )
        from src.harnesses.neuralcad.candidate_groups import CandidateTargetGroup
        from src.harnesses.neuralcad.models import Operation
        from src.harnesses.neuralcad.observer import inspect_step
        from src.harnesses.neuralcad.trace import file_sha256

        board = self.root / "board.png"
        Image.new("RGB", (32, 32), "white").save(board)
        base = EditTask(
            request_id="prune-propagation",
            instruction="Round the front-center edge by 0.5 mm.",
            step_path=self.source,
        )
        snapshot = inspect_step(base)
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
        task = base.model_copy(
            update={
                "metadata": {
                    "candidate_target_groups": [
                        group.model_dump(mode="json") for group in groups
                    ]
                }
            }
        )
        report = PerceptionReport(
            source_sha256=snapshot.source_sha256,
            outcome=FocusOutcome.FOCUSED,
            candidate_group_ids=("TG01", "TG02"),
            selected_group_ids=("TG01",),
            pruned_group_ids=pruned,
            focus_view_count=1,
            judge_name="stub-judge",
            renderer_name="stub-renderer",
        )
        packet = PerceptionPacket(
            request_id=task.request_id,
            source_sha256=snapshot.source_sha256,
            outcome=FocusOutcome.FOCUSED,
            selected_group_ids=("TG01",),
            pruned_group_ids=pruned,
            focus_views=(
                FocusView(
                    name="focus_TG01",
                    parent_view_name="front",
                    image_path=str(board),
                    image_sha256=file_sha256(board),
                    group_ids=("TG01",),
                ),
            ),
            report=report,
        )
        label = "pruned" if pruned else "clean"
        return Harness(planner=None, perception=_StubPerception(packet)).run(
            task, self.root / label
        )

    def test_pruned_group_ids_reach_the_result(self) -> None:
        result = self._run(("TG02",))

        self.assertEqual(result.perception_pruned_group_ids, ("TG02",))

    def test_a_run_without_prunes_records_an_empty_tuple(self) -> None:
        result = self._run(())

        self.assertEqual(result.perception_pruned_group_ids, ())

    def test_a_run_without_perception_records_an_empty_tuple(self) -> None:
        planner = _ScriptedPlanner(
            [_draft([_step("S1", ["O1"])], [_obligation("O1", "Move the part.")])]
        )
        task = EditTask(
            request_id="no-perception",
            instruction="Move the part.",
            step_path=self.source,
            metadata={"require_obligation_ledger": True},
        )
        result = Harness(planner=planner).run(task, self.root / "no-perception")

        self.assertEqual(result.perception_pruned_group_ids, ())


if __name__ == "__main__":
    unittest.main()
