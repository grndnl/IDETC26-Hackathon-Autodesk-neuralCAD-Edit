"""Primitive-dialect normalization fixtures for declared tools and creations.

These live beside :mod:`tests.test_plan_normalization` rather than inside it so
neither file outgrows the repository's 2,000-line ceiling. They share that
module's fixture builders, because a fixture that drifts from the one the rest
of the normalizer is tested with would be testing a different payload shape.
"""

from __future__ import annotations

import copy
import unittest
from typing import Any, cast

from src.harnesses.neuralcad.capabilities.catalog import CAPABILITY_REGISTRY
from src.harnesses.neuralcad.models import Operation
from src.harnesses.neuralcad.parameter_binding import (
    ParameterBindingError,
    bind_operation_parameters,
)
from src.harnesses.neuralcad.plan_normalization import normalize_plan_payload
from tests.test_plan_normalization import _first_step, _plan_step, _snapshot


class TubeOuterMeasureTests(unittest.TestCase):
    """A tube's unqualified radius reaches the outer field the binder reads."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def _recorded_groove_step(self) -> dict[str, Any]:
        """Public-48 request 21's grip-groove tool, exactly as recorded.

        Source: ``experiments/public48/artifacts/argus5_r2/cases/
        21-ZK22J6VYRKQ2RTFD-1758874422-1403751/run_01/routes/typed_direct/
        attempt_02_raw.json``. The recorded tube labels its inner radius and
        leaves the other one unqualified, which is the dialect
        ``capabilities/runtime._make_primitive`` reads and this harness
        publishes.
        """

        return _plan_step(
            Operation.BOOLEAN_CUT.value,
            {
                "tool": {
                    "axis_xyz": [1.0, 0.0, 0.0],
                    "height_mm": 0.1,
                    "inner_radius_mm": 0.95,
                    "kind": "tube",
                    "radius_mm": 1.06,
                    "start_xyz_mm": [6.072639, 3.51, 2.943179],
                }
            },
            kind="solid",
        )

    def test_a_bare_tube_radius_binds_as_the_outer_measure(self) -> None:
        before = self._recorded_groove_step()
        parameters = cast("dict[str, Any]", _first_step(before)["parameters"])
        with self.assertRaisesRegex(
            ParameterBindingError,
            r"primitive\.outer_diameter_mm must be numeric\.",
        ):
            bind_operation_parameters(
                Operation.BOOLEAN_CUT,
                copy.deepcopy(parameters),
            )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        normalized = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        bound, _ = bind_operation_parameters(
            Operation.BOOLEAN_CUT,
            copy.deepcopy(normalized),
        )
        tool = cast("dict[str, Any]", bound["tool"])
        self.assertEqual(tool["radius_mm"], 1.06)
        self.assertEqual(tool["inner_radius_mm"], 0.95)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["tube_outer_measure"],
        )
        normalization = result.normalizations[0]
        self.assertEqual(
            normalization.path,
            "steps[0].parameters.tool.outer_radius_mm",
        )
        self.assertIn("inner measure", normalization.rationale)

    def test_an_unambiguous_or_labelled_measure_is_untouched(self) -> None:
        fixtures = (
            {
                "kind": "tube",
                "height_mm": 0.1,
                "inner_radius_mm": 0.95,
                "outer_radius_mm": 1.06,
            },
            {
                "kind": "tube",
                "height_mm": 0.1,
                "inner_diameter_mm": 1.9,
                "outer_diameter_mm": 2.12,
            },
            {"kind": "tube", "height_mm": 0.1, "radius_mm": 1.06},
            {"kind": "cylinder", "height_mm": 0.1, "radius_mm": 1.06},
        )
        for primitive in fixtures:
            with self.subTest(primitive=sorted(primitive)):
                before = _plan_step(
                    Operation.BOOLEAN_CUT.value,
                    {"tool": primitive},
                    kind="solid",
                )

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                self.assertEqual(result.payload, before)
                self.assertEqual(result.normalizations, ())


class RedundantPrimitiveCreationTests(unittest.TestCase):
    """A primitive a later boolean re-declares as its tool is not created twice."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    @staticmethod
    def _sleeve() -> dict[str, Any]:
        """Public-48 request 21's bridging sleeve, exactly as recorded.

        Source: ``experiments/public48/artifacts/argus5_r2/cases/
        21-ZK22J6VYRKQ2RTFD-1758874422-1403751/run_01/routes/typed_direct/
        attempt_01_raw.json``, whose ``S1`` created this sleeve and whose ``S2``
        re-declared it as the tool of the union that publishes it.
        """

        return {
            "axis_xyz": [1.0, 0.0, 0.0],
            "height_mm": 3.049997,
            "inner_radius_mm": 0.85,
            "kind": "tube",
            "outer_radius_mm": 0.95,
            "start_xyz_mm": [4.597641, 3.51, 2.943179],
        }

    def _payload(
        self,
        *,
        tool: dict[str, Any] | None = None,
        creation_obligations: list[str] | None = None,
        reversed_order: bool = False,
    ) -> dict[str, Any]:
        creation = {
            "step_id": "S1",
            "operation": Operation.CREATE_PRIMITIVE.value,
            "obligation_ids": creation_obligations or ["O1"],
            "target_description": "Create the bridging sleeve.",
            "target_selector": None,
            "parameters": {"primitive": self._sleeve()},
            "rationale": "The sleeve spans the measured gap.",
        }
        union = {
            "step_id": "S2",
            "operation": Operation.BOOLEAN_ADD.value,
            "obligation_ids": ["O1"],
            "target_description": "Fuse the sleeve into the source solid.",
            "target_selector": {"kind": "solid"},
            "parameters": {"tool": tool if tool is not None else self._sleeve()},
            "rationale": "The union publishes the sleeve as one solid.",
        }
        steps = [union, creation] if reversed_order else [creation, union]
        return {
            "task_summary": "Bridge a measured gap with one sleeve.",
            "steps": steps,
            "constraints": ["Preserve unrelated geometry."],
            "success_criteria": ["The bridge is one solid."],
        }

    def test_a_re_declared_creation_is_dropped(self) -> None:
        before = self._payload()

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        steps = cast("list[dict[str, Any]]", result.payload["steps"])
        self.assertEqual([step["step_id"] for step in steps], ["S2"])
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["redundant_primitive_creation"],
        )
        normalization = result.normalizations[0]
        self.assertEqual(normalization.path, "steps")
        self.assertEqual(normalization.before, "S1")
        self.assertIn("duplicate solid", normalization.rationale)

    def test_a_creation_the_plan_still_needs_is_kept(self) -> None:
        different = {**self._sleeve(), "outer_radius_mm": 1.2}
        fixtures = {
            "different_tool": self._payload(tool=different),
            "sole_obligation_owner": self._payload(creation_obligations=["O2"]),
            "creation_after_the_union": self._payload(reversed_order=True),
        }
        for label, before in fixtures.items():
            with self.subTest(case=label):
                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                steps = cast("list[dict[str, Any]]", result.payload["steps"])
                self.assertEqual(len(steps), 2)
                self.assertEqual(
                    [
                        item
                        for item in result.normalizations
                        if item.rule == "redundant_primitive_creation"
                    ],
                    [],
                )


if __name__ == "__main__":
    unittest.main()
