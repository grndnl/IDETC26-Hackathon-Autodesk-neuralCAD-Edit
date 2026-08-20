"""The catalog may not advertise an operation no executor can perform.

The planner system prompt is rendered straight out of
:mod:`capabilities.catalog`, so every word of a ``parameter_contract`` is a
promise made to a model that cannot check it.  A promise the executor does not
keep costs a whole route: a plan that takes the advertised path dies at
execution with a parameter error, and the trace records a planning defect where
the defect is in the catalog.

Three rules are enforced here, weakest to strongest:

* every parameter name a contract mentions must exist in the package -- a name
  that appears nowhere is advertised and implemented by nobody;
* the ``repeat`` family's contracts must name exactly the placement parameters
  and pattern kinds the executors publish, in both directions, so neither can
  drift away from the other;
* every advertised pattern kind and copy placement must reach an implementation
  when it is actually executed.

The known limitation is that a contract written as prose rather than as
parameter names cannot be checked mechanically; the second rule exists because
``copy`` once advertised "or rotation copies" in prose for an executor that
implemented translations only.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import cadquery as cq

from src.harnesses.neuralcad import (
    EditTask,
    Harness,
    HarnessStatus,
    PlannerMetadata,
    capability_prompt,
)
from src.harnesses.neuralcad.capabilities.catalog import CAPABILITY_REGISTRY
from src.harnesses.neuralcad.capabilities.copy_placement import (
    COPY_PLACEMENT_PARAMETERS,
)
from src.harnesses.neuralcad.capabilities.runtime import (
    GENERIC_PATTERN_KINDS,
    CatalogExecutionError,
    execute_generic_copy,
    execute_generic_pattern,
)
from src.harnesses.neuralcad.executor import TYPED_PATTERN_KINDS
from src.harnesses.neuralcad.models import EditStep, Operation
from src.harnesses.neuralcad.observer import _shape_records

_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "harnesses" / "neuralcad"
_SNAKE_TOKEN = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_ENUM_VOCABULARY = re.compile(r"\b([a-z_]+)=([a-z_]+(?:\|[a-z_]+)+)")
_LIST_PARAMETER = re.compile(r"\b([a-z][a-z0-9_]*)=\[")


def _package_source() -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(_PACKAGE.rglob("*.py"))
    )


def _contract_tokens(contract: str) -> set[str]:
    return set(_SNAKE_TOKEN.findall(contract))


def _enum_alternatives(contract: str, name: str) -> set[str]:
    for field, alternatives in _ENUM_VOCABULARY.findall(contract):
        if field == name:
            return set(alternatives.split("|"))
    raise AssertionError(f"Contract does not declare a {name!r} vocabulary: {contract}")


def _rotor(blade_angles_deg: tuple[float, ...]) -> cq.Shape:
    """Build a hub on the Z axis carrying one radial blade per given angle."""

    hub = cq.Workplane("XY").circle(10.0).extrude(20.0).translate((0.0, 0.0, -10.0))
    solids: list[cq.Shape] = [cast(cq.Shape, hub.val())]
    for angle in blade_angles_deg:
        blade = cq.Workplane("XY").box(40.0, 6.0, 8.0).translate((30.0, 0.0, 0.0))
        shape = cast(cq.Shape, blade.val())
        solids.append(shape.rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), angle))
    return cast(cq.Shape, cq.Compound.makeCompound(solids))


def _solid_handles(root: cq.Shape) -> list[str]:
    return [handle for handle, _, _ in _shape_records("solid", list(root.Solids()))]


class DraftPlanner:
    """Replay one fixed plan draft so no model call is needed."""

    name = "capability-contract-test-planner"
    metadata = PlannerMetadata(model="deterministic-capability-contract-planner")

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps

    def propose(self, task: Any, snapshot: Any, feedback: Any) -> dict[str, Any]:
        return {
            "task_summary": task.instruction,
            "steps": self.steps,
            "constraints": ["Keep every unrelated source solid unchanged."],
            "success_criteria": ["The advertised operation produces valid geometry."],
            "assumptions": [],
            "uncertainties": [],
        }


class ContractGroundingTests(unittest.TestCase):
    """A contract may not name a parameter that exists nowhere in the package."""

    def test_every_contract_token_exists_in_the_implementation(self) -> None:
        source = _package_source()
        ungrounded: dict[str, list[str]] = {}
        for operation, spec in CAPABILITY_REGISTRY.items():
            tokens = _contract_tokens(spec.parameter_contract)
            tokens.update(spec.required_parameters)
            missing = sorted(token for token in tokens if token not in source)
            if missing:
                ungrounded[operation.value] = missing

        self.assertEqual(ungrounded, {})

    def test_the_rendered_prompt_carries_every_contract(self) -> None:
        rendered = capability_prompt()

        for operation, spec in CAPABILITY_REGISTRY.items():
            self.assertIn(operation.value, rendered)
            self.assertIn(spec.parameter_contract, rendered)


class RepeatFamilyContractTests(unittest.TestCase):
    """The repeat family's contracts and executors publish the same dialect."""

    def test_the_copy_contract_names_exactly_the_published_placements(self) -> None:
        # A step-level placement is written ``name=[`` in the contract; the
        # fields inside a placement record are not step parameters.
        contract = CAPABILITY_REGISTRY[Operation.COPY].parameter_contract

        advertised = set(_LIST_PARAMETER.findall(contract))

        self.assertEqual(advertised, set(COPY_PLACEMENT_PARAMETERS))

    def test_the_pattern_contract_names_exactly_the_executable_kinds(self) -> None:
        contract = CAPABILITY_REGISTRY[Operation.PATTERN].parameter_contract

        advertised = _enum_alternatives(contract, "pattern_kind")

        self.assertEqual(
            advertised,
            set(GENERIC_PATTERN_KINDS) | set(TYPED_PATTERN_KINDS),
        )

    def test_an_unadvertised_pattern_kind_is_refused_by_the_executor(self) -> None:
        root = _rotor((0.0, 90.0))
        step = EditStep(
            step_id="unknown-kind",
            operation=Operation.PATTERN,
            target_handles=tuple(_solid_handles(root)[1:]),
            parameters={"pattern_kind": "helical", "copy_count": 1},
        )

        with self.assertRaises(CatalogExecutionError) as caught:
            execute_generic_pattern(root, step)

        self.assertIn("does not support", str(caught.exception))


class AdvertisedOperationsExecuteTests(unittest.TestCase):
    """Every advertised alternative reaches an implementation when executed."""

    def setUp(self) -> None:
        self.root = _rotor((0.0, 90.0))
        self.handles = _solid_handles(self.root)

    def _pattern(self, parameters: dict[str, Any]) -> Any:
        step = EditStep(
            step_id="advertised",
            operation=Operation.PATTERN,
            target_handles=tuple(self.handles[1:]),
            parameters=parameters,
        )
        return execute_generic_pattern(self.root, step)

    def test_every_generic_pattern_kind_runs_its_own_implementation(self) -> None:
        parameters: dict[str, dict[str, Any]] = {
            "linear": {"copy_count": 1, "step_xyz_mm": [0.0, 0.0, 60.0]},
            "circular": {
                "copy_count": 1,
                "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                "axis_direction_xyz": [0.0, 0.0, 1.0],
                "total_angle_deg": 360.0,
            },
            "rotational_symmetry": {"copy_count": 1},
        }
        self.assertEqual(set(parameters), set(GENERIC_PATTERN_KINDS))

        for kind, extra in parameters.items():
            with self.subTest(pattern_kind=kind):
                execution = self._pattern({"pattern_kind": kind, **extra})

                self.assertEqual(
                    execution.step_result.applied_parameters["pattern_kind"],
                    kind,
                )
                self.assertEqual(
                    execution.expected_solids,
                    len(execution.candidate.Solids()),
                )

    def test_every_published_copy_placement_creates_a_copy_on_its_own(self) -> None:
        placements: dict[str, Any] = {
            "translations_xyz_mm": [[0.0, 0.0, 60.0]],
            "rotation_copies": [
                {
                    "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                    "axis_direction_xyz": [0.0, 0.0, 1.0],
                    "angle_deg": 200.0,
                }
            ],
        }
        self.assertEqual(set(placements), set(COPY_PLACEMENT_PARAMETERS))

        for name, value in placements.items():
            with self.subTest(placement=name):
                step = EditStep(
                    step_id="advertised-copy",
                    operation=Operation.COPY,
                    target_handles=(self.handles[1],),
                    parameters={name: value},
                )

                execution = execute_generic_copy(self.root, step)

                self.assertEqual(
                    execution.step_result.applied_parameters["created_copy_count"],
                    1,
                )
                self.assertEqual(
                    execution.expected_solids,
                    len(execution.candidate.Solids()),
                )


class SymmetryPatternIsPlannableTests(unittest.TestCase):
    """A plan may name the symmetry solver and have it run end to end."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="neuralcad-capability-contract-")
        self.root = Path(self.temp.name)
        self.source = self.root / "rotor.step"
        cq.exporters.export(_rotor((0.0, 90.0)), str(self.source))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_a_rotational_symmetry_pattern_plan_executes(self) -> None:
        steps = [
            {
                "step_id": "third-blade",
                "operation": "pattern",
                "target_description": "Both existing blades of the rotor.",
                "parameters": {"pattern_kind": "rotational_symmetry", "copy_count": 1},
                "rationale": "Place one more instance where the blades leave the gap.",
                "target_selector": {
                    "kind": "solid",
                    "scope": "multiple",
                    "count": 2,
                    "rank_by": "smallest_volume",
                },
            }
        ]
        task = EditTask(
            request_id="rotational-symmetry-plan",
            instruction="Add a third blade to the rotor.",
            step_path=self.source,
            metadata={},
        )

        result = Harness(planner=DraftPlanner(steps), execute=True).run(
            task,
            self.root / "run",
        )

        self.assertEqual(result.status, HarnessStatus.EXECUTED, result.status)
        assert result.execution is not None
        self.assertEqual(result.execution.output_solids, 4)
        applied = result.execution.steps[0].applied_parameters
        self.assertEqual(applied["pattern_kind"], "rotational_symmetry")
        self.assertEqual(applied["placed_angles_deg"], [225.0])
        self.assertEqual(applied["placement_policy"], "preserve_rotational_symmetry")


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    unittest.main()
