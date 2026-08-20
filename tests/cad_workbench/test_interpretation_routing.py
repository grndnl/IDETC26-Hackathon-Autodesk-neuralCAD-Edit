from __future__ import annotations

import unittest

from src.cad_workbench.edit_decision import (
    DecisionAlternative,
    DecisionClause,
    EditDecision,
    MaterialChoice,
)
from src.cad_workbench.interpretation_routing import route_interpretation


def _decision(request: str, *, count: int | None = None) -> EditDecision:
    return EditDecision(
        task_id="task",
        source_clauses=(
            DecisionClause("request-000", request, "GEOMETRY_CHANGING", True),
        ),
        target="request-named feature",
        operation="edit",
        parameters=(),
        placement=None,
        orientation=None,
        extent=None,
        feature_count=count,
        preservation=("preserve unrelated geometry",),
        material_choices=(),
        evidence_ids=("s-000000",),
        limitations=(),
    )


class InterpretationRoutingTests(unittest.TestCase):
    def test_direct_numeric_chamfer_bypasses_interpretation_challenge(self) -> None:
        request = "Apply a 0.2 mm chamfer to the four vertical edges."

        route = route_interpretation(request, _decision(request, count=4))

        self.assertFalse(route.challenge_required)
        self.assertEqual(route.reasons, ())

    def test_relational_same_as_other_side_requires_challenge(self) -> None:
        request = "Make the radii the same as the other side."

        route = route_interpretation(request, _decision(request))

        self.assertTrue(route.challenge_required)
        self.assertIn("relational_language", route.reasons)

    def test_approximate_button_placement_requires_challenge(self) -> None:
        request = "Place the button approximately near the upper right corner."

        route = route_interpretation(request, _decision(request))

        self.assertTrue(route.challenge_required)
        self.assertIn("editor_discretion", route.reasons)

    def test_external_product_reference_requires_challenge(self) -> None:
        request = "Shape the grip to match the Acme XR-4 product reference."

        route = route_interpretation(request, _decision(request))

        self.assertTrue(route.challenge_required)
        self.assertIn("external_reference", route.reasons)

    def test_explicit_pattern_count_bypasses_but_editor_chosen_count_does_not(self) -> None:
        explicit = "Create a circular pattern of exactly six holes."
        discretionary = "Create a circular pattern with an appropriate number of holes."

        self.assertFalse(
            route_interpretation(explicit, _decision(explicit, count=6)).challenge_required
        )
        routed = route_interpretation(discretionary, _decision(discretionary))
        self.assertTrue(routed.challenge_required)
        self.assertIn("editor_discretion", routed.reasons)

    def test_geometry_changing_material_choice_always_requires_challenge(self) -> None:
        request = "Add a slot."
        base = _decision(request)
        choice = MaterialChoice(
            choice_id="choice-1",
            dimension="ORIENTATION",
            materiality="GEOMETRY_CHANGING",
            confidence="SUPPORTED",
            fixed_context=(("target", "front face"),),
            alternatives=(
                DecisionAlternative("alt-horizontal", "horizontal"),
                DecisionAlternative("alt-vertical", "vertical"),
            ),
            selected_alternative_id="alt-horizontal",
            rationale="The long face axis supports this orientation.",
        )
        decision = EditDecision.from_data(
            {**base.to_data(), "material_choices": [choice.to_data()]}
        )

        route = route_interpretation(request, decision)

        self.assertTrue(route.challenge_required)
        self.assertEqual(route.material_choice_ids, ("choice-1",))
        self.assertIn("declared_material_choice", route.reasons)


if __name__ == "__main__":
    unittest.main()
