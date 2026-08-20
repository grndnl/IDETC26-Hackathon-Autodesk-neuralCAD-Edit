"""Focused-perception target lock: what a plan may and may not bind.

The lock exists so a focused run cannot quietly edit a candidate group that
active perception did not select, nor quietly drop one that it did.  Those are
two separate guarantees, and the tests below keep them separate, because an
earlier revision folded them into one per-step equality check that also rejected
plans for the unrelated sin of splitting the work across steps.
"""

from __future__ import annotations

import unittest

from src.harnesses.neuralcad.models import (
    EditPlan,
    EditStep,
    Operation,
    TargetSelector,
)
from src.harnesses.neuralcad.runner import _focused_target_lock_issues

_SHA = "a" * 64


def _plan(*bindings: tuple[str, tuple[str, ...] | None]) -> EditPlan:
    """Build the smallest plan whose steps bind the given candidate groups.

    ``None`` marks a step that defers its target to runtime, which the lock
    exempts because it names no group at all.
    """

    steps = tuple(
        EditStep(
            step_id=step_id,
            operation=Operation.FILLET_EDGES,
            target_selector=(
                TargetSelector(kind="solid", defer_to_runtime=True)
                if groups is None
                else TargetSelector(kind="solid", candidate_group_ids=groups)
            ),
        )
        for step_id, groups in bindings
    )
    return EditPlan(
        source_sha256=_SHA,
        summary="focused lock fixture",
        steps=steps,
        success_criteria=("the fixture plan is checked, never executed",),
    )


def _codes(
    plan: EditPlan,
    focused_group_ids: tuple[str, ...] | None,
    *,
    allow_subset: bool = False,
) -> list[str]:
    issues = _focused_target_lock_issues(
        plan,
        focused_group_ids,
        allow_subset=allow_subset,
    )
    return [issue.code for issue in issues]


class FocusedTargetLockTests(unittest.TestCase):
    def test_unfocused_run_is_not_locked_at_all(self) -> None:
        self.assertEqual(_codes(_plan(("S1", ("TG09",))), None), [])

    def test_one_step_binding_the_whole_focus_is_accepted(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG01", "TG02"))), ("TG01", "TG02")),
            [],
        )

    def test_focus_split_across_steps_is_accepted(self) -> None:
        """The regression this rewrite exists for.

        Public-48 request 38 focuses the top and bottom slot groups, and the
        planner correctly emits one step per group.  Requiring each step to
        repeat the whole focused tuple rejected that plan at preflight, which is
        why every route on that request returned nothing.
        """

        self.assertEqual(
            _codes(_plan(("S1", ("TG01",)), ("S3", ("TG02",))), ("TG01", "TG02")),
            [],
        )

    def test_binding_order_does_not_matter(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG02", "TG01"))), ("TG01", "TG02")),
            [],
        )

    def test_reaching_outside_the_focus_is_still_rejected(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG01",)), ("S2", ("TG07",))), ("TG01", "TG02")),
            ["focused_target_lock_violation"],
        )

    def test_binding_no_group_at_all_is_still_rejected(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ())), ("TG01",)),
            ["focused_target_lock_violation"],
        )

    def test_dropping_a_focused_group_is_rejected_as_incomplete(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG01",))), ("TG01", "TG02")),
            ["focused_target_lock_incomplete"],
        )

    def test_incomplete_coverage_is_tolerated_under_allow_subset(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG01",))), ("TG01", "TG02"), allow_subset=True),
            [],
        )

    def test_allow_subset_still_rejects_reaching_outside_the_focus(self) -> None:
        self.assertEqual(
            _codes(_plan(("S1", ("TG07",))), ("TG01", "TG02"), allow_subset=True),
            ["focused_target_lock_violation"],
        )

    def test_deferred_steps_neither_violate_nor_cover(self) -> None:
        self.assertEqual(_codes(_plan(("S1", None)), ("TG01",)), [])
        self.assertEqual(
            _codes(_plan(("S1", None), ("S2", ("TG01",))), ("TG01", "TG02")),
            ["focused_target_lock_incomplete"],
        )

    def test_a_violation_names_the_step_it_came_from(self) -> None:
        issues = _focused_target_lock_issues(
            _plan(("S1", ("TG01",)), ("S2", ("TG07",))),
            ("TG01", "TG02"),
        )
        self.assertEqual([issue.step_id for issue in issues], ["S2"])

    def test_incompleteness_is_not_reported_on_top_of_a_violation(self) -> None:
        """One cause, one issue: a step reaching outside also fails to cover."""

        self.assertEqual(
            _codes(_plan(("S1", ("TG07",))), ("TG01", "TG02")),
            ["focused_target_lock_violation"],
        )


if __name__ == "__main__":
    unittest.main()
