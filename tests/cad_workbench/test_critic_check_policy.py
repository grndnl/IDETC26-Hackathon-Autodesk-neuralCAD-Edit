from __future__ import annotations

import unittest

from src.cad_workbench.critic_check_policy import required_candidate_checks
from src.cad_workbench.edit_decision import DecisionClause, EditDecision


def _decision(
    request: str,
    *,
    parameters: tuple[str, ...] = (),
    feature_count: int | None = None,
    preservation: tuple[str, ...] = (),
) -> EditDecision:
    return EditDecision(
        task_id="task",
        source_clauses=(
            DecisionClause("request-000", request, "GEOMETRY_CHANGING", True),
        ),
        target="requested feature",
        operation="edit",
        parameters=parameters,
        placement=None,
        orientation=None,
        extent=None,
        feature_count=feature_count,
        preservation=preservation,
        material_choices=(),
        evidence_ids=("s-000000",),
        limitations=(),
    )


class CriticCheckPolicyTests(unittest.TestCase):
    def test_structural_validity_is_the_only_unconditional_check(self) -> None:
        decision = _decision("Round the selected corner.")

        self.assertEqual(required_candidate_checks(decision), {"structural_validity"})

    def test_literal_dimensions_count_and_preservation_activate_existing_checks(
        self,
    ) -> None:
        decision = _decision(
            "Add two 0.2 mm chamfers without changing the holes.",
            parameters=("distance=0.2 mm",),
            feature_count=2,
            preservation=("preserve the holes",),
        )

        self.assertEqual(
            required_candidate_checks(decision),
            {
                "explicit_dimensions",
                "feature_count",
                "preservation",
                "structural_validity",
            },
        )

    def test_descriptive_numbers_without_length_units_do_not_force_measurement(self) -> None:
        decision = _decision(
            "Move the part along axis 2.",
            parameters=("axis=2",),
        )

        self.assertEqual(required_candidate_checks(decision), {"structural_validity"})


if __name__ == "__main__":
    unittest.main()
