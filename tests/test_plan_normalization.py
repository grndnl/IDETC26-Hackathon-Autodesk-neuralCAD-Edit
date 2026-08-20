"""Deterministic planner-dialect normalization fixtures."""

from __future__ import annotations

import copy
import json
import unittest
from collections.abc import Mapping
from typing import Any, cast

from pydantic import ValidationError

from src.harnesses.neuralcad.capabilities.catalog import (
    CAPABILITY_REGISTRY,
    CapabilitySpec,
    required_parameters_for,
)
from src.harnesses.neuralcad.feature_construction import FeatureContract
from src.harnesses.neuralcad.feature_contract_compiler import (
    canonicalize_feature_contract,
)
from src.harnesses.neuralcad.models import (
    BoundingBox,
    EditContract,
    GeometrySummary,
    Operation,
    SceneSnapshot,
)
from src.harnesses.neuralcad.parameter_binding import (
    ParameterBindingError,
    bind_operation_parameters,
)
from src.harnesses.neuralcad.plan_normalization import (
    normalize_contract,
    normalize_plan_payload,
)


def _snapshot() -> SceneSnapshot:
    bbox = BoundingBox(
        size_xyz_mm=(10.0, 10.0, 10.0),
        center_xyz_mm=(0.0, 0.0, 0.0),
        min_xyz_mm=(-5.0, -5.0, -5.0),
        max_xyz_mm=(5.0, 5.0, 5.0),
    )
    return SceneSnapshot(
        source_path="source.step",
        source_sha256="a" * 64,
        import_container="solid",
        root_shape="Solid",
        summary=GeometrySummary(
            valid=True,
            solids=1,
            faces=6,
            edges=12,
            vertices=8,
            volume_mm3=1000.0,
            area_mm2=600.0,
            bbox=bbox,
            face_geometry_counts={"PLANE": 6},
            edge_geometry_counts={"LINE": 12},
        ),
        features=(),
    )


def _plan_step(
    operation: str,
    parameters: dict[str, object],
    *,
    kind: str = "edge",
) -> dict[str, object]:
    return {
        "task_summary": "Exercise one normalization fixture.",
        "steps": [
            {
                "step_id": "S1",
                "operation": operation,
                "target_description": "The fixture target.",
                "target_selector": {"kind": kind},
                "parameters": parameters,
                "rationale": "The fixture isolates one planner dialect rewrite.",
            }
        ],
        "constraints": ["Preserve unrelated geometry."],
        "success_criteria": ["The requested edit is represented."],
    }


def _first_step(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the single step of a fixture payload with a concrete type."""

    return cast("list[dict[str, Any]]", payload["steps"])[0]


class PlanNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def test_route_from_fields_rewrites_a_derived_geometry_route(self) -> None:
        before = {
            "contract": {
                "objective": "Extend one source-grounded lever.",
                "hard_constraints": ["Preserve the explicit length."],
                "invariants": ["Keep the lever attached."],
                "parameters": [
                    {
                        "name": "target_scope",
                        "source": "geometry_derived",
                        "value": "front_lever",
                        "units": None,
                        "rationale": "The source geometry resolves the target.",
                    }
                ],
                "free_parameters": [],
                "missing_decisions": [],
                "assumptions": [],
                "route": "direct",
            },
            "variants": [{}],
        }
        original = copy.deepcopy(before)
        expected = copy.deepcopy(before)
        expected["contract"]["route"] = "geometry_grounded"

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(before, original)
        self.assertEqual(result.payload, expected)
        self.assertEqual(len(result.normalizations), 1)
        normalization = result.normalizations[0]
        self.assertEqual(normalization.rule, "route_from_fields")
        self.assertEqual(normalization.path, "contract.route")
        self.assertEqual(normalization.before, "direct")
        self.assertEqual(normalization.after, "geometry_grounded")

    def test_dedupe_parameter_names_keeps_the_first_record_and_fills_nulls(
        self,
    ) -> None:
        before = {
            "objective": "Apply the user-stated radius_mm without changing it.",
            "hard_constraints": ["Preserve the requested radius."],
            "invariants": ["Preserve unrelated geometry."],
            "parameters": [
                {
                    "name": "radius_mm",
                    "source": "explicit",
                    "value": None,
                    "units": None,
                    "rationale": "The first record owns the requested parameter.",
                },
                {
                    "name": "radius_mm",
                    "source": "geometry_derived",
                    "value": 2.0,
                    "units": "mm",
                    "rationale": "A later duplicate must not replace the first source.",
                },
            ],
            "free_parameters": [],
            "missing_decisions": [],
            "assumptions": [],
            "route": "direct",
        }
        original = copy.deepcopy(before)
        expected = copy.deepcopy(before)
        expected["parameters"] = [
            {
                "name": "radius_mm",
                "source": "explicit",
                "value": 2.0,
                "units": "mm",
                "rationale": "The first record owns the requested parameter.",
            }
        ]

        result = normalize_contract(before)

        self.assertEqual(before, original)
        self.assertEqual(result.contract, expected)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["dedupe_parameter_names"],
        )
        self.assertEqual(
            result.normalizations[0].path,
            "contract.parameters[1]",
        )
        EditContract.model_validate(result.contract)
        self.assertEqual(normalize_contract(result.contract).normalizations, ())

    def test_free_parameter_record_synthesizes_only_a_textually_grounded_name(
        self,
    ) -> None:
        before = {
            "objective": "Choose a conservative radius_mm for the new opening.",
            "hard_constraints": ["Keep the opening inside its host face."],
            "invariants": ["Preserve unrelated geometry."],
            "free_parameters": ["radius_mm"],
            "missing_decisions": [],
            "assumptions": [],
            "route": "bounded_variants",
        }
        expected = copy.deepcopy(before)
        expected["parameters"] = [
            {
                "name": "radius_mm",
                "source": "unresolved",
                "value": None,
                "units": None,
                "rationale": (
                    "free_parameter_record synthesized this unresolved parameter "
                    "because its name is present in the contract objective or hard "
                    "constraints."
                ),
            }
        ]

        result = normalize_contract(before)

        self.assertEqual(result.contract, expected)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["free_parameter_record"],
        )
        EditContract.model_validate(result.contract)
        self.assertEqual(normalize_contract(result.contract).normalizations, ())

    def test_free_parameter_record_drops_an_ungrounded_name(self) -> None:
        before = {
            "objective": "Round the selected edge.",
            "hard_constraints": ["Preserve the surrounding faces."],
            "invariants": ["Preserve unrelated geometry."],
            "parameters": [],
            "free_parameters": ["phantom_radius_mm"],
            "missing_decisions": [],
            "assumptions": [],
            "route": "direct",
        }
        expected = copy.deepcopy(before)
        expected["free_parameters"] = []

        result = normalize_contract(before)

        self.assertEqual(result.contract, expected)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["free_parameter_record"],
        )
        self.assertEqual(result.normalizations[0].before, "phantom_radius_mm")
        self.assertIsNone(result.normalizations[0].after)
        EditContract.model_validate(result.contract)
        self.assertEqual(normalize_contract(result.contract).normalizations, ())

    def test_free_parameter_provenance_coerces_only_the_bookkeeping_source(
        self,
    ) -> None:
        before = {
            "objective": "Choose a radius_mm for the optional finish.",
            "hard_constraints": ["Do not change the target edge."],
            "invariants": ["Preserve unrelated geometry."],
            "parameters": [
                {
                    "name": "radius_mm",
                    "source": "explicit",
                    "value": 2.0,
                    "units": "mm",
                    "rationale": "The numeric value stays exactly as supplied.",
                }
            ],
            "free_parameters": ["radius_mm"],
            "missing_decisions": [],
            "assumptions": [],
            "route": "bounded_variants",
        }
        expected = copy.deepcopy(before)
        expected["parameters"][0]["source"] = "design_policy"

        result = normalize_contract(before)

        self.assertEqual(result.contract, expected)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["free_parameter_provenance"],
        )
        self.assertEqual(result.normalizations[0].before, "explicit")
        self.assertEqual(result.normalizations[0].after, "design_policy")
        self.assertEqual(result.contract["parameters"][0]["value"], 2.0)
        EditContract.model_validate(result.contract)
        self.assertEqual(normalize_contract(result.contract).normalizations, ())

    def test_route_from_fields_reconciles_each_validator_route_case(self) -> None:
        fixtures = (
            (
                {
                    "parameters": [
                        {
                            "name": "radius_mm",
                            "source": "unresolved",
                            "value": None,
                            "units": "mm",
                            "rationale": "The requester left the radius open.",
                        }
                    ],
                    "free_parameters": ["radius_mm"],
                    "missing_decisions": [],
                    "route": "direct",
                },
                "bounded_variants",
            ),
            (
                {
                    "parameters": [
                        {
                            "name": "host_face",
                            "source": "geometry_derived",
                            "value": "TG01",
                            "units": None,
                            "rationale": "The source resolves the host.",
                        }
                    ],
                    "free_parameters": [],
                    "missing_decisions": [],
                    "route": "direct",
                },
                "geometry_grounded",
            ),
            (
                {
                    "parameters": [],
                    "free_parameters": [],
                    "missing_decisions": [],
                    "route": "bounded_variants",
                },
                "direct",
            ),
            (
                {
                    "parameters": [],
                    "free_parameters": [],
                    "missing_decisions": ["Choose the profile family."],
                    "route": "bounded_variants",
                },
                "concept_branches",
            ),
            (
                {
                    "parameters": [],
                    "free_parameters": [],
                    "missing_decisions": [],
                    "route": "concept_branches",
                },
                "direct",
            ),
        )
        for fields, expected_route in fixtures:
            with self.subTest(before=fields["route"], expected=expected_route):
                before = {
                    "objective": "Apply the requested edit.",
                    "hard_constraints": ["Preserve unrelated geometry."],
                    "invariants": ["Preserve the target relationship."],
                    "assumptions": [],
                    **copy.deepcopy(fields),
                }

                result = normalize_contract(before)

                self.assertEqual(result.contract["route"], expected_route)
                self.assertEqual(
                    [item.rule for item in result.normalizations],
                    ["route_from_fields"],
                )
                EditContract.model_validate(result.contract)
                self.assertEqual(normalize_contract(result.contract).normalizations, ())

    def test_variant_count_from_route_records_a_single_branch_waiver(self) -> None:
        before = {
            "contract": {
                "objective": "Round one edge with a bounded radius choice.",
                "hard_constraints": ["Round one source edge."],
                "invariants": ["Preserve unrelated geometry."],
                "parameters": [
                    {
                        "name": "radius_mm",
                        "source": "design_policy",
                        "value": 1.0,
                        "units": "mm",
                        "rationale": "The requester delegated the radius.",
                    }
                ],
                "free_parameters": ["radius_mm"],
                "missing_decisions": [],
                "assumptions": [],
                "route": "bounded_variants",
            },
            "variants": [{"variant_id": "V1"}],
        }

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(len(result.normalizations), 1)
        normalization = result.normalizations[0]
        self.assertEqual(normalization.rule, "variant_count_from_route")
        self.assertEqual(normalization.path, "variants")
        self.assertEqual(normalization.before, 1)
        self.assertEqual(normalization.after, 1)
        self.assertIn("waived", normalization.rationale)

    def test_parameter_alias_converts_the_frozen_alias_table(self) -> None:
        extent_spec = CapabilitySpec(
            operation=Operation.FILLET_EDGES,
            family="edge_finish",
            summary="Fixture capability with a declared extent.",
            target_kinds=("edge",),
            required_parameters=("extent_mm",),
            parameter_contract="extent_mm",
        )
        fixtures = (
            (
                Operation.FILLET_EDGES.value,
                {"hole_diameter_mm": 6.0},
                {"radius_mm": 3.0},
                CAPABILITY_REGISTRY,
            ),
            (
                Operation.FILLET_EDGES.value,
                {"diameter_mm": 8.0},
                {"radius_mm": 4.0},
                CAPABILITY_REGISTRY,
            ),
            (
                Operation.FILLET_EDGES.value,
                {"fillet_radius_mm": 2.5},
                {"radius_mm": 2.5},
                CAPABILITY_REGISTRY,
            ),
            (
                Operation.CHAMFER_EDGES.value,
                {"chamfer_size_mm": 1.25},
                {"distance_mm": 1.25},
                CAPABILITY_REGISTRY,
            ),
            (
                Operation.FILLET_EDGES.value,
                {"depth_mm": 12.0},
                {"extent_mm": 12.0},
                {Operation.FILLET_EDGES: extent_spec},
            ),
        )
        for operation, before_parameters, after_parameters, catalog in fixtures:
            with self.subTest(before=before_parameters):
                before = _plan_step(operation, before_parameters)
                expected = _plan_step(operation, after_parameters)

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=catalog,
                )

                self.assertEqual(result.payload, expected)
                self.assertEqual(
                    [item.rule for item in result.normalizations],
                    ["parameter_alias"],
                )

    def test_placement_side_vocabulary_uses_the_capability_dialect(self) -> None:
        before = _plan_step(
            Operation.CONSTRUCT_AND_ATTACH.value,
            {
                "feature": {"kind": "ring"},
                "placement": {"anchor": "face_center", "side": "positive"},
            },
            kind="face",
        )
        expected = copy.deepcopy(before)
        expected["steps"][0]["parameters"]["placement"]["side"] = "outward"

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, expected)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["placement_side_vocabulary"],
        )

    def test_placement_side_vocabulary_can_reverse_to_signed_sides(self) -> None:
        signed_spec = CapabilitySpec(
            operation=Operation.CONSTRUCT_AND_ATTACH,
            family="construct",
            summary="Fixture capability with signed placement sides.",
            target_kinds=("face",),
            required_parameters=("feature", "placement"),
            parameter_contract="placement={side=positive|negative}",
        )
        before = _plan_step(
            Operation.CONSTRUCT_AND_ATTACH.value,
            {
                "feature": {"kind": "ring"},
                "placement": {"anchor": "face_center", "side": "inward"},
            },
            kind="face",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog={Operation.CONSTRUCT_AND_ATTACH: signed_spec},
        )

        parameters = _first_step(result.payload)["parameters"]
        self.assertEqual(parameters["placement"]["side"], "negative")
        self.assertEqual(result.normalizations[0].rule, "placement_side_vocabulary")

    def test_operation_alias_rewrites_only_an_unambiguous_catalog_match(self) -> None:
        before = _plan_step("fillet", {"radius_mm": 1.0}, kind="edge")

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(
            result.payload["steps"][0]["operation"],
            Operation.FILLET_EDGES.value,
        )
        self.assertEqual(result.normalizations[0].rule, "operation_alias")

        ambiguous = _plan_step("edge_finish", {"radius_mm": 1.0}, kind="edge")
        unresolved = normalize_plan_payload(
            copy.deepcopy(ambiguous),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )
        self.assertEqual(unresolved.payload, ambiguous)
        self.assertEqual(
            [item.rule for item in unresolved.normalizations],
            ["operation_alias_declined"],
        )
        self.assertEqual(unresolved.normalizations[0].before, "edge_finish")
        self.assertEqual(unresolved.normalizations[0].after, "edge_finish")
        self.assertIn("chamfer_edges", unresolved.normalizations[0].rationale)
        self.assertIn("fillet_edges", unresolved.normalizations[0].rationale)

    def test_operation_alias_binds_an_invented_name_that_only_one_entry_fits(
        self,
    ) -> None:
        """An unrecognised name resolves only when exactly one entry fits it."""

        before = _plan_step(
            "rotate_instances_about_axis",
            {
                "axis_start_xyz_mm": [0.0, 0.0, 0.0],
                "axis_direction_xyz": [0.0, 0.0, 1.0],
                "angle_deg": 45.0,
            },
            kind="solid",
        )

        result = normalize_plan_payload(
            copy.deepcopy(before),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(
            _first_step(result.payload)["operation"],
            Operation.ROTATE.value,
        )
        self.assertEqual(
            _first_step(result.payload)["parameters"],
            _first_step(before)["parameters"],
        )
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["operation_alias"],
        )

    def test_operation_alias_declines_a_name_no_single_entry_fits(self) -> None:
        """An invented name whose parameters fit nothing is left alone."""

        before = _plan_step(
            "sculpt_the_solid",
            {"amount": 3.0},
            kind="solid",
        )

        result = normalize_plan_payload(
            copy.deepcopy(before),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["operation_alias_declined"],
        )
        self.assertIn("matches no catalog name", result.normalizations[0].rationale)

    def test_recipe_primitive_alias_repairs_the_frozen_spanner_failure(
        self,
    ) -> None:
        """Frozen regression for Public-48 request 04.

        ``cases/04-B7A2N74ZJBF9MZHU-1770166308-11235/run_01/routes/typed_direct/
        execution_attempt_02/failure.json`` recorded
        ``ExecutionError: Unsupported boolean-add primitive 'spanner-fill'``
        for the plan payload frozen below. ``compiler.py`` dispatches the recipe
        on ``slot_depth_fill`` and reads ``depth_reduction_mm`` and
        ``preserve_parallel_gap_mm``.
        """

        before = _plan_step(
            Operation.BOOLEAN_ADD.value,
            {
                "cutout_shallower_by_mm": 10.0,
                "parallel_surface_spacing_mm": 20.0,
                "primitive": "spanner-fill",
            },
            kind="solid",
        )

        result = normalize_plan_payload(
            copy.deepcopy(before),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(
            _first_step(result.payload)["parameters"],
            {
                "depth_reduction_mm": 10.0,
                "preserve_parallel_gap_mm": 20.0,
                "primitive": "slot_depth_fill",
            },
        )
        self.assertEqual(
            _first_step(result.payload)["target_selector"],
            _first_step(before)["target_selector"],
        )
        self.assertEqual(
            [item.rule for item in result.normalizations],
            [
                "recipe_primitive_alias",
                "recipe_primitive_parameter",
                "recipe_primitive_parameter",
            ],
        )

    def test_recipe_primitive_alias_ignores_an_unknown_primitive(self) -> None:
        before = _plan_step(
            Operation.BOOLEAN_ADD.value,
            {"primitive": "handle-fill", "depth_reduction_mm": 10.0},
            kind="solid",
        )

        result = normalize_plan_payload(
            copy.deepcopy(before),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(result.normalizations, ())

    def test_recipe_primitive_alias_never_overwrites_a_supplied_dimension(
        self,
    ) -> None:
        before = _plan_step(
            Operation.BOOLEAN_ADD.value,
            {
                "cutout_shallower_by_mm": 10.0,
                "depth_reduction_mm": 4.0,
                "primitive": "spanner-fill",
            },
            kind="solid",
        )

        result = normalize_plan_payload(
            copy.deepcopy(before),
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        parameters = result.payload["steps"][0]["parameters"]
        self.assertEqual(parameters["depth_reduction_mm"], 4.0)
        self.assertEqual(parameters["cutout_shallower_by_mm"], 10.0)
        self.assertEqual(parameters["primitive"], "slot_depth_fill")
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["recipe_primitive_alias"],
        )

    def test_unit_normalization_converts_only_unit_named_fields(self) -> None:
        fixtures = (
            ({"length_cm": 5.0}, {"length_mm": 50.0}),
            ({"length_inch": 2.0}, {"length_mm": 50.8}),
        )
        for before_parameters, after_parameters in fixtures:
            with self.subTest(before=before_parameters):
                before = _plan_step(
                    Operation.ADD_COAXIAL_PIN.value,
                    before_parameters,
                    kind="face",
                )
                expected = _plan_step(
                    Operation.ADD_COAXIAL_PIN.value,
                    after_parameters,
                    kind="face",
                )

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                self.assertEqual(result.payload, expected)
                self.assertEqual(result.normalizations[0].rule, "unit_normalization")

        magnitude_only = _plan_step(
            Operation.ADD_COAXIAL_PIN.value,
            {"length": 5.0},
            kind="face",
        )
        unchanged = normalize_plan_payload(
            magnitude_only,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )
        self.assertEqual(unchanged.payload, magnitude_only)
        self.assertEqual(unchanged.normalizations, ())

    def test_explicit_user_radius_passes_through_untouched(self) -> None:
        plan = _plan_step(Operation.FILLET_EDGES.value, {"radius_mm": 2.0})
        before = {
            "contract": {
                "objective": "Apply the requested 2 mm radius.",
                "hard_constraints": ["The radius is exactly 2 mm."],
                "invariants": ["Preserve unrelated geometry."],
                "parameters": [
                    {
                        "name": "radius_mm",
                        "source": "explicit",
                        "value": 2.0,
                        "units": "mm",
                        "rationale": "The requester stated the dimension.",
                    }
                ],
                "free_parameters": [],
                "missing_decisions": [],
                "assumptions": [],
                "route": "direct",
            },
            "variants": [{"variant_id": "V1", "plan": plan}],
        }

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        before_bytes = json.dumps(
            before,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode()
        after_bytes = json.dumps(
            result.payload,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode()
        self.assertEqual(after_bytes, before_bytes)
        self.assertEqual(result.normalizations, ())

    def test_consistent_payload_is_a_complete_no_op(self) -> None:
        before = _plan_step(
            Operation.CONSTRUCT_AND_ATTACH.value,
            {
                "feature": {"kind": "ring"},
                "placement": {"anchor": "face_center", "side": "outward"},
            },
            kind="face",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(result.normalizations, ())


def _recorded_port_contract(
    horizontal: str,
    vertical: str,
    radius_mm: float,
) -> dict[str, Any]:
    """One feature contract exactly as public-48 request 37 recorded it.

    Source: ``experiments/public48/artifacts/final48_s0b/cases/
    37-SUJ2G2UMJQR7PMBX-1759203600-26663/run_01/routes/typed_direct/
    attempt_02_raw.json`` and the ``typed_focused`` bounded copies beside it.
    """

    return {
        "extent": {"affected_owner_scope": "host", "policy": "through_host"},
        "feature_kind": "opening",
        "placement": {
            "frame_policy": "strict",
            "horizontal": horizontal,
            "margin_policy": "equal_side_and_vertical",
            "reference_view": "right",
            "vertical": vertical,
        },
        "profile": {"kind": "circle", "radius_mm": radius_mm},
    }


def _compiled_contract(step: Mapping[str, Any]) -> FeatureContract:
    """Validate a step's contract exactly as ``compiler`` would."""

    parameters = cast("dict[str, Any]", step["parameters"])
    canonical, _ = canonicalize_feature_contract(parameters.get("feature_contract"))
    return FeatureContract.model_validate(canonical)


class PlacementMarginPolicyTests(unittest.TestCase):
    """``equal_side_and_vertical`` repairs keep the declared placement."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def test_a_declared_corner_survives_and_the_policy_is_downgraded(self) -> None:
        before = _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {"feature_contract": _recorded_port_contract("right", "upper", 7.9375)},
            kind="face",
        )
        with self.assertRaisesRegex(
            ValidationError,
            "equal_side_and_vertical requires horizontal=center and a lower or "
            "upper placement",
        ):
            _compiled_contract(_first_step(before))
        original = copy.deepcopy(before)

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(before, original)
        contract = _compiled_contract(_first_step(result.payload))
        self.assertEqual(contract.placement.horizontal, "right")
        self.assertEqual(contract.placement.vertical, "upper")
        self.assertEqual(contract.placement.margin_policy, "none")
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["placement_margin_policy"],
        )
        normalization = result.normalizations[0]
        self.assertEqual(
            normalization.path,
            "steps[0].parameters.feature_contract.placement.margin_policy",
        )
        self.assertEqual(normalization.before, "equal_side_and_vertical")
        self.assertEqual(normalization.after, "none")
        self.assertIn("horizontal centring the policy asserts", normalization.rationale)

    def test_a_vacuous_vertical_clause_is_downgraded(self) -> None:
        before = _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {"feature_contract": _recorded_port_contract("center", "center", 4.0)},
            kind="face",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        contract = _compiled_contract(_first_step(result.payload))
        self.assertEqual(contract.placement.horizontal, "center")
        self.assertEqual(contract.placement.vertical, "center")
        self.assertEqual(contract.placement.margin_policy, "none")
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["placement_margin_policy"],
        )
        self.assertIn(
            "no vertical gap to equalise",
            result.normalizations[0].rationale,
        )

    def test_an_honourable_policy_is_left_untouched(self) -> None:
        before = _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {"feature_contract": _recorded_port_contract("center", "lower", 4.0)},
            kind="face",
        )
        self.assertEqual(
            _compiled_contract(_first_step(before)).placement.margin_policy,
            "equal_side_and_vertical",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(result.normalizations, ())

    def test_a_left_and_right_pair_keeps_two_distinct_positions(self) -> None:
        """Public-48 request 26 declares a left boss and a right boss.

        Centring the horizontal relation to satisfy the policy would collapse
        both onto the same point, so the repair must move the policy instead.
        """

        payload = _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {"feature_contract": _recorded_port_contract("left", "center", 3.0)},
            kind="face",
        )
        steps = cast("list[dict[str, Any]]", payload["steps"])
        second = copy.deepcopy(steps[0])
        second["step_id"] = "S2"
        second["parameters"] = {
            "feature_contract": _recorded_port_contract("right", "center", 3.0)
        }
        steps.append(second)

        result = normalize_plan_payload(
            payload,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        normalized = cast("list[dict[str, Any]]", result.payload["steps"])
        placements = [
            _compiled_contract(step).placement.horizontal for step in normalized
        ]
        self.assertEqual(placements, ["left", "right"])
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["placement_margin_policy", "placement_margin_policy"],
        )


class BoundedVariantParameterTests(unittest.TestCase):
    """A required parameter nested under bounded variants is lifted, not invented."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def _step(self, variants: list[dict[str, Any]]) -> dict[str, Any]:
        return _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {"bounded_variants": variants},
            kind="face",
        )

    def test_the_central_numeric_copy_is_lifted(self) -> None:
        """Public-48 request 37's typed-focused radius ladder.

        Source: ``experiments/public48/artifacts/final48_s0b/cases/
        37-SUJ2G2UMJQR7PMBX-1759203600-26663/run_01/routes/typed_focused/
        attempt_01_raw.json``.
        """

        before = self._step(
            [
                {
                    "design_policy": "compact_standard_port",
                    "feature_contract": _recorded_port_contract(
                        "right", "upper", 15.875
                    ),
                },
                {
                    "design_policy": "nominal_standard_port",
                    "feature_contract": _recorded_port_contract(
                        "right", "upper", 19.05
                    ),
                },
                {
                    "design_policy": "large_standard_port",
                    "feature_contract": _recorded_port_contract(
                        "right", "upper", 22.225
                    ),
                },
            ]
        )
        with self.assertRaisesRegex(
            ValidationError,
            "Input should be a valid dictionary or instance of FeatureContract",
        ):
            _compiled_contract(_first_step(before))

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        contract = _compiled_contract(_first_step(result.payload))
        self.assertEqual(contract.profile.radius_mm, 19.05)
        self.assertEqual(contract.placement.horizontal, "right")
        self.assertEqual(contract.placement.vertical, "upper")
        lift = result.normalizations[0]
        self.assertEqual(lift.rule, "bounded_variant_parameter")
        self.assertEqual(lift.path, "steps[0].parameters.feature_contract")
        self.assertIsNone(lift.before)
        self.assertIn("nominal_standard_port", lift.rationale)
        self.assertIn("profile.radius_mm", lift.rationale)

    def test_a_tie_is_broken_towards_the_earliest_copy(self) -> None:
        """Public-48 request 26 offers a 3 mm and a 4 mm boss and nothing between."""

        before = self._step(
            [
                {
                    "policy": "compact",
                    "feature_contract": _recorded_port_contract("left", "center", 3.0),
                },
                {
                    "policy": "nominal",
                    "feature_contract": _recorded_port_contract("left", "center", 4.0),
                },
            ]
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(
            _compiled_contract(_first_step(result.payload)).profile.radius_mm,
            3.0,
        )
        self.assertIn("compact", result.normalizations[0].rationale)

    def test_identical_copies_are_lifted_without_a_centrality_argument(self) -> None:
        contract = _recorded_port_contract("center", "lower", 4.0)
        before = self._step(
            [
                {"variant_id": "V1", "feature_contract": copy.deepcopy(contract)},
                {"variant_id": "V2", "feature_contract": copy.deepcopy(contract)},
            ]
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        lifted = cast(
            "dict[str, Any]",
            cast("dict[str, Any]", _first_step(result.payload)["parameters"])[
                "feature_contract"
            ],
        )
        self.assertEqual(lifted, contract)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["bounded_variant_parameter"],
        )
        self.assertIn(
            "carries the same value",
            result.normalizations[0].rationale,
        )

    def test_a_non_numeric_choice_is_declined(self) -> None:
        """Public-48 request 21 offers two different reference views, not two sizes."""

        first = _recorded_port_contract("center", "lower", 4.0)
        second = copy.deepcopy(first)
        second["placement"]["reference_view"] = "left"
        before = self._step(
            [
                {"variant_id": "V1", "feature_contract": first},
                {"variant_id": "V2", "feature_contract": second},
            ]
        )
        original = copy.deepcopy(before)

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, original)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["bounded_variant_parameter_declined"],
        )
        self.assertIn(
            "non-numeric field 'placement.reference_view'",
            result.normalizations[0].rationale,
        )

    def test_a_structural_mismatch_is_declined(self) -> None:
        first = _recorded_port_contract("center", "lower", 4.0)
        second = copy.deepcopy(first)
        second["placement"]["offset_horizontal_mm"] = 2.0
        before = self._step(
            [
                {"variant_id": "V1", "feature_contract": first},
                {"variant_id": "V2", "feature_contract": second},
            ]
        )
        original = copy.deepcopy(before)

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, original)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["bounded_variant_parameter_declined"],
        )
        self.assertIn(
            "do not share one field structure",
            result.normalizations[0].rationale,
        )

    def test_a_supplied_parameter_is_never_overwritten(self) -> None:
        supplied = _recorded_port_contract("center", "lower", 9.0)
        before = _plan_step(
            Operation.CONSTRUCT_FEATURE.value,
            {
                "feature_contract": supplied,
                "bounded_variants": [
                    {
                        "variant_id": "V1",
                        "feature_contract": _recorded_port_contract(
                            "center", "lower", 3.0
                        ),
                    },
                    {
                        "variant_id": "V2",
                        "feature_contract": _recorded_port_contract(
                            "center", "lower", 4.0
                        ),
                    },
                ],
            },
            kind="face",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(
            _compiled_contract(_first_step(result.payload)).profile.radius_mm,
            9.0,
        )
        self.assertEqual(result.normalizations, ())


def _missing_required(step: Mapping[str, Any]) -> list[str]:
    """Report exactly what ``checker`` and ``compiler`` would still reject.

    Both call ``capabilities/catalog.required_parameters_for``, so the fixtures
    below assert against the enforced contract itself rather than against a
    hand-copied list of names.
    """

    parameters = cast("dict[str, Any]", step["parameters"])
    operation = Operation(cast("str", step["operation"]))
    return [
        name
        for name in required_parameters_for(operation, parameters)
        if parameters.get(name) is None
    ]


def _recorded_retaining_head_step(profile_kind: str = "circle") -> dict[str, Any]:
    """Public-48 request 02's typed-direct extrusion, as it was recorded.

    Source: ``experiments/public48/artifacts/final48_s1/cases/
    02-3YH2WFSRM22W7DKT-1769773335-525203/run_01/routes/typed_direct/
    attempt_02_raw.json``. Both offered retaining heads nest ``radius_mm`` and
    ``depth_mm`` as bare numbers, and ``radius_mm`` is required at all only
    because the step declares a circular profile.
    """

    return _plan_step(
        Operation.EXTRUDE_PROFILE.value,
        {
            "anchor_uv_fraction": [0.5, 0.5],
            "bounded_variants": [
                {
                    "depth_mm": 2.0,
                    "design_policy": (
                        "Use the source 4.3 mm circular feature radius and 2.0 mm "
                        "source plate-thickness scale for compact retaining heads."
                    ),
                    "radius_mm": 4.3,
                    "variant_id": "low_profile_link_retainer",
                },
                {
                    "depth_mm": 4.0,
                    "design_policy": (
                        "Use the source 4.4 mm circular feature radius and 4.0 mm "
                        "source end-feature thickness scale for more substantial "
                        "retaining heads."
                    ),
                    "radius_mm": 4.4,
                    "variant_id": "heavy_duty_link_retainer",
                },
            ],
            "mode": "add",
            "profile_kind": profile_kind,
        },
        kind="face",
    )


def _recorded_flange_step(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Public-48 request 45's typed-direct flange with its bounded hole ladder.

    Source: ``experiments/public48/artifacts/final48_s2/cases/
    45-B7A2N74ZJBF9MZHU-1770172545-5244548/run_01/routes/typed_direct/
    attempt_02_raw.json``. Its variants carry no identifier of their own, so the
    audit record falls back to the offered position.
    """

    return _plan_step(
        Operation.CONSTRUCT_PERIMETER_FLANGE.value,
        {
            "bounded_variants": variants,
            "hole_count": 4,
            "preserve_inner_openings": True,
            "thickness_mm": 5.0,
            "width_mm": 20.0,
        },
        kind="face",
    )


class ScalarBoundedVariantParameterTests(unittest.TestCase):
    """A bare nested value is one offered choice, read by the same two rules.

    ``bounded_variants`` entries that nest a required parameter as a bare number,
    string or boolean state exactly what an object-nested copy states. These
    fixtures hold the object path's decisions fixed while the bare-value path is
    admitted: the same centrality preference, the same tie-break towards the
    earliest variant, the same refusal to choose between non-numeric offers, and
    an audit record on every lift and every refusal.
    """

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def _normalize(self, payload: dict[str, Any]) -> Any:
        return normalize_plan_payload(
            payload,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

    def test_the_recorded_scalar_ladder_binds_every_enforced_parameter(self) -> None:
        before = _recorded_retaining_head_step()
        self.assertEqual(
            _missing_required(_first_step(before)),
            ["depth_mm", "radius_mm"],
        )

        result = self._normalize(before)

        parameters = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        self.assertEqual(parameters["depth_mm"], 2.0)
        self.assertEqual(parameters["radius_mm"], 4.3)
        self.assertEqual(_missing_required(_first_step(result.payload)), [])
        self.assertEqual(
            [(item.rule, item.path) for item in result.normalizations],
            [
                ("bounded_variant_parameter", "steps[0].parameters.depth_mm"),
                ("bounded_variant_parameter", "steps[0].parameters.radius_mm"),
            ],
        )
        for item in result.normalizations:
            self.assertIsNone(item.before)
            self.assertIn("low_profile_link_retainer", item.rationale)
            self.assertIn("intent_router._bounded_median_bonus", item.rationale)
            self.assertIn("intent_router.select_intent_variant", item.rationale)
        self.assertEqual(
            [item.after for item in result.normalizations],
            [2.0, 4.3],
        )
        # Both offers sit the same distance from their midpoint, so the lift is
        # the tie-break towards the earliest variant, not the first value seen:
        # the offered pairs are (2.0, 4.0) and (4.3, 4.4).
        self.assertEqual(
            cast("list[dict[str, Any]]", parameters["bounded_variants"])[0][
                "variant_id"
            ],
            "low_profile_link_retainer",
        )

    def test_only_the_enforced_contract_pulls_a_nested_parameter_up(self) -> None:
        """``radius_mm`` is required by the declared profile kind, not by name."""

        circular = self._normalize(_recorded_retaining_head_step("circle"))
        rectangular = self._normalize(_recorded_retaining_head_step("rectangle"))

        circular_parameters = cast(
            "dict[str, Any]", _first_step(circular.payload)["parameters"]
        )
        rectangular_parameters = cast(
            "dict[str, Any]", _first_step(rectangular.payload)["parameters"]
        )
        self.assertEqual(circular_parameters["radius_mm"], 4.3)
        self.assertNotIn("radius_mm", rectangular_parameters)
        self.assertEqual(rectangular_parameters["depth_mm"], 2.0)
        self.assertEqual(
            [item.path for item in rectangular.normalizations],
            ["steps[0].parameters.depth_mm"],
        )

    def test_a_nested_discriminator_pulls_up_the_dimension_it_selects(self) -> None:
        """The enforced set is re-read after a lift, not frozen before the first."""

        before = _recorded_retaining_head_step()
        parameters = cast("dict[str, Any]", _first_step(before)["parameters"])
        profile_kind = parameters.pop("profile_kind")
        for variant in cast("list[dict[str, Any]]", parameters["bounded_variants"]):
            variant["profile_kind"] = profile_kind
        self.assertEqual(
            _missing_required(_first_step(before)),
            ["profile_kind", "depth_mm"],
        )

        result = self._normalize(before)

        lifted = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        self.assertEqual(lifted["profile_kind"], "circle")
        self.assertEqual(lifted["radius_mm"], 4.3)
        self.assertEqual(_missing_required(_first_step(result.payload)), [])

    def test_a_bare_value_and_its_object_encoding_choose_the_same_offer(self) -> None:
        """The centrality rule and its tie-break do not read the encoding."""

        ladders: list[tuple[list[float], int]] = [
            ([3.0, 4.0, 5.0], 1),
            ([4.3, 4.4], 0),
            ([2.0, 4.0], 0),
            ([1.0, 10.0, 2.0], 2),
            ([6.0, 2.0, 4.0], 2),
        ]
        for offers, expected in ladders:
            with self.subTest(offers=offers):
                bare = self._normalize(
                    _recorded_flange_step(
                        [
                            {"variant_id": f"V{index}", "hole_diameter_mm": offer}
                            for index, offer in enumerate(offers)
                        ]
                    )
                )
                nested = self._normalize(
                    _recorded_flange_step(
                        [
                            {
                                "variant_id": f"V{index}",
                                "hole_diameter_mm": {"value": offer, "units": "mm"},
                            }
                            for index, offer in enumerate(offers)
                        ]
                    )
                )

                bare_parameters = cast(
                    "dict[str, Any]", _first_step(bare.payload)["parameters"]
                )
                nested_parameters = cast(
                    "dict[str, Any]", _first_step(nested.payload)["parameters"]
                )
                self.assertEqual(bare_parameters["hole_diameter_mm"], offers[expected])
                self.assertIn(bare_parameters["hole_diameter_mm"], offers)
                self.assertEqual(
                    nested_parameters["hole_diameter_mm"],
                    {"value": offers[expected], "units": "mm"},
                )
                self.assertEqual(
                    bare.normalizations[0].rationale.replace(
                        "the nested value itself", "value"
                    ),
                    nested.normalizations[0].rationale,
                )

    def test_a_ladder_without_an_identifier_names_its_offered_position(self) -> None:
        """Request 45's own variants, which carry no policy name of their own."""

        before = _recorded_flange_step(
            [
                {
                    "assumption": "Use four small mounting holes only if approved.",
                    "hole_diameter_mm": 3.0,
                    "hole_edge_offset_mm": 5.0,
                },
                {
                    "assumption": "Use four medium mounting holes only if approved.",
                    "hole_diameter_mm": 4.0,
                    "hole_edge_offset_mm": 7.5,
                },
                {
                    "assumption": "Use four large mounting holes only if approved.",
                    "hole_diameter_mm": 5.0,
                    "hole_edge_offset_mm": 10.0,
                },
            ]
        )
        self.assertEqual(
            _missing_required(_first_step(before)),
            ["hole_diameter_mm", "hole_edge_offset_mm"],
        )

        result = self._normalize(before)

        parameters = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        self.assertEqual(parameters["hole_diameter_mm"], 4.0)
        self.assertEqual(parameters["hole_edge_offset_mm"], 7.5)
        self.assertEqual(_missing_required(_first_step(result.payload)), [])
        self.assertIn("'bounded_variants[1]'", result.normalizations[0].rationale)

    def test_identical_bare_copies_lift_without_a_centrality_argument(self) -> None:
        """Public-48 request 01 offers two grids that agree on the pattern kind.

        Source: ``experiments/public48/artifacts/final48_s0/cases/
        01-3YH2WFSRM22W7DKT-1769773134-1453462/run_01/routes/typed_direct/
        attempt_02_raw.json``.
        """

        before = _plan_step(
            Operation.PATTERN.value,
            {
                "bounded_variants": [
                    {
                        "columns": 3,
                        "pattern_kind": "through_hole_grid",
                        "rows": 2,
                        "variant_id": "moderate_weight_reduction",
                    },
                    {
                        "columns": 4,
                        "pattern_kind": "through_hole_grid",
                        "rows": 3,
                        "variant_id": "high_weight_reduction",
                    },
                ]
            },
            kind="solid",
        )
        self.assertEqual(_missing_required(_first_step(before)), ["pattern_kind"])

        result = self._normalize(before)

        parameters = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        self.assertEqual(parameters["pattern_kind"], "through_hole_grid")
        self.assertEqual(_missing_required(_first_step(result.payload)), [])
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["bounded_variant_parameter"],
        )
        self.assertIn("carries the same value", result.normalizations[0].rationale)

    def test_an_undecidable_bare_choice_declines_with_its_record(self) -> None:
        """Nothing is invented when the harness's own rules do not decide."""

        refusals: tuple[tuple[str, list[Any], str], ...] = (
            (
                "different words",
                ["through_hole_grid", "radial_grid"],
                "non-numeric field 'the nested value itself'",
            ),
            (
                "numbers written as text",
                ["3.0", "4.0"],
                "non-numeric field 'the nested value itself'",
            ),
            (
                "true and false",
                [True, False],
                "non-numeric field 'the nested value itself'",
            ),
            (
                "an object beside a bare value",
                [{"value": 3.0}, 4.0],
                "do not share one field structure",
            ),
        )
        for label, offers, expected in refusals:
            with self.subTest(shape=label):
                before = _plan_step(
                    Operation.PATTERN.value,
                    {
                        "bounded_variants": [
                            {"variant_id": f"V{index}", "pattern_kind": offer}
                            for index, offer in enumerate(offers)
                        ]
                    },
                    kind="solid",
                )
                original = copy.deepcopy(before)

                result = self._normalize(before)

                self.assertEqual(result.payload, original)
                self.assertEqual(
                    [item.rule for item in result.normalizations],
                    ["bounded_variant_parameter_declined"],
                )
                record = result.normalizations[0]
                self.assertEqual(record.path, "steps[0].parameters.pattern_kind")
                self.assertIsNone(record.before)
                self.assertIsNone(record.after)
                self.assertIn(expected, record.rationale)

    def test_a_partly_offered_choice_declines_rather_than_guessing(self) -> None:
        """Two of three variants naming a size is an incomplete offer, not a vote."""

        before = _recorded_flange_step(
            [
                {"variant_id": "V0", "hole_diameter_mm": 3.0},
                {"variant_id": "V1", "hole_diameter_mm": 4.0},
                {"variant_id": "V2"},
            ]
        )
        original = copy.deepcopy(before)

        result = self._normalize(before)

        self.assertEqual(result.payload, original)
        self.assertEqual(
            [(item.rule, item.path) for item in result.normalizations],
            [
                (
                    "bounded_variant_parameter_declined",
                    "steps[0].parameters.hole_diameter_mm",
                )
            ],
        )
        self.assertIn(
            "only 2 of 3 bounded variants nest an object or a bare value",
            result.normalizations[0].rationale,
        )

    def test_an_unoffered_parameter_stays_silent(self) -> None:
        """A parameter no variant mentions is not this pass's business."""

        before = _recorded_flange_step(
            [
                {
                    "variant_id": "V0",
                    "hole_diameter_mm": 3.0,
                    "hole_edge_offset_mm": 5.0,
                },
                {
                    "variant_id": "V1",
                    "hole_diameter_mm": 4.0,
                    "hole_edge_offset_mm": 7.5,
                },
            ]
        )
        del cast("dict[str, Any]", _first_step(before)["parameters"])["thickness_mm"]

        result = self._normalize(before)

        parameters = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        self.assertNotIn("thickness_mm", parameters)
        self.assertEqual(
            _missing_required(_first_step(result.payload)), ["thickness_mm"]
        )
        self.assertEqual(
            [item.path for item in result.normalizations],
            [
                "steps[0].parameters.hole_diameter_mm",
                "steps[0].parameters.hole_edge_offset_mm",
            ],
        )


class VectorShapeTests(unittest.TestCase):
    """Single-vector fields are canonicalized; ambiguous shapes are refused."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def _primitive_step(self, placement: dict[str, Any]) -> dict[str, Any]:
        return _plan_step(
            Operation.BOOLEAN_ADD.value,
            {
                "tool_primitive": {
                    "kind": "cylinder",
                    "dimensions": {"height_mm": 10.0, "radius_mm": 2.0},
                    "placement": placement,
                }
            },
            kind="solid",
        )

    def test_the_shapes_a_planner_emits_become_three_numbers(self) -> None:
        fixtures = (
            ({"x": 1.0, "y": 2.0, "z": 3.0}, "an x/y/z object"),
            ({"x_mm": 1.0, "y_mm": 2.0, "z_mm": 3.0}, "an x/y/z object"),
            ("1, 2, 3", "a three-number text vector"),
            ("1 2 3", "a three-number text vector"),
            ([[1.0, 2.0, 3.0]], "a single-element nesting of one vector"),
            (["1", "2", "3"], "a three-element list"),
        )
        for authored, shape in fixtures:
            with self.subTest(authored=authored):
                before = self._primitive_step({"center_xyz_mm": authored})

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                parameters = cast(
                    "dict[str, Any]", _first_step(result.payload)["parameters"]
                )
                primitive = cast("dict[str, Any]", parameters["tool_primitive"])
                placement = cast("dict[str, Any]", primitive["placement"])
                self.assertEqual(placement["center_xyz_mm"], [1.0, 2.0, 3.0])
                self.assertEqual(
                    [item.rule for item in result.normalizations],
                    ["vector_shape"],
                )
                self.assertIn(shape, result.normalizations[0].rationale)

    def test_an_underivable_shape_is_declined_rather_than_padded(self) -> None:
        fixtures = (
            ([1.0, 2.0], "third axis underivable"),
            ("1, 2", "the text carries 2 number(s)"),
            ({"x": 1.0, "y": 2.0}, "exactly one of z/z_mm"),
            ([1.0, "left", 3.0], "not a finite number"),
        )
        for authored, reason in fixtures:
            with self.subTest(authored=authored):
                before = self._primitive_step({"center_xyz_mm": authored})
                original = copy.deepcopy(before)

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                self.assertEqual(result.payload, original)
                self.assertEqual(
                    [item.rule for item in result.normalizations],
                    ["vector_shape_declined"],
                )
                self.assertIn(reason, result.normalizations[0].rationale)

    def test_a_canonical_vector_and_a_plural_field_are_untouched(self) -> None:
        before = _plan_step(
            Operation.BOOLEAN_ADD.value,
            {
                "tool_primitive": {
                    "kind": "cylinder",
                    "dimensions": {"height_mm": 10.0, "radius_mm": 2.0},
                    "placement": {
                        "axis_direction_xyz": [0, 1, 0],
                        "center_xyz_mm": [-87.0206, 187.823519, 0.0],
                    },
                },
                "translations_xyz_mm": [[0.0, 43.18, 0.0], [0.0, -43.18, 0.0]],
            },
            kind="solid",
        )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        self.assertEqual(result.payload, before)
        self.assertEqual(result.normalizations, ())


class PrimitiveBasePointTests(unittest.TestCase):
    """A declared base centre reaches the field the executor reads it from."""

    def setUp(self) -> None:
        self.snapshot = _snapshot()

    def _recorded_neck_step(self) -> dict[str, Any]:
        """Public-48 request 39's pouring neck, exactly as recorded.

        Source: ``experiments/public48/artifacts/final48_s2/cases/
        39-SUJ2G2UMJQR7PMBX-1759203739-2515829/run_01/routes/typed_direct/
        attempt_02_raw.json``. The recorded cap sits at ``187.823519 + 19.05``,
        which is the neck base plus the neck height, so the authored point is the
        base of the tube and not its mid-height centre.
        """

        return _plan_step(
            Operation.BOOLEAN_ADD.value,
            {
                "tool_primitive": {
                    "dimensions": {
                        "height_mm": 19.05,
                        "inner_diameter_mm": 25.4,
                        "outer_diameter_mm": 38.1,
                    },
                    "kind": "tube",
                    "placement": {
                        "axis_direction_xyz": [0, 1, 0],
                        "base_center_xyz_mm": [-87.0206, 187.823519, 0.0],
                    },
                }
            },
            kind="solid",
        )

    def test_a_tube_base_centre_binds_without_a_half_height_shift(self) -> None:
        before = self._recorded_neck_step()
        parameters = cast("dict[str, Any]", _first_step(before)["parameters"])
        with self.assertRaisesRegex(
            ParameterBindingError,
            r"primitive\.placement\.center_xyz_mm must contain three numbers\.",
        ):
            bind_operation_parameters(
                Operation.BOOLEAN_ADD,
                copy.deepcopy(parameters),
            )

        result = normalize_plan_payload(
            before,
            self.snapshot,
            catalog=CAPABILITY_REGISTRY,
        )

        normalized = cast("dict[str, Any]", _first_step(result.payload)["parameters"])
        bound, _ = bind_operation_parameters(
            Operation.BOOLEAN_ADD,
            copy.deepcopy(normalized),
        )
        tool = cast("dict[str, Any]", bound["tool"])
        self.assertEqual(tool["start_xyz_mm"], [-87.0206, 187.823519, 0.0])
        self.assertEqual(tool["height_mm"], 19.05)
        self.assertEqual(
            [item.rule for item in result.normalizations],
            ["primitive_base_point"],
        )
        normalization = result.normalizations[0]
        self.assertEqual(
            normalization.path,
            "steps[0].parameters.tool_primitive.start_xyz_mm",
        )
        self.assertIn("half its height", normalization.rationale)

    def test_a_box_and_a_supplied_base_point_are_untouched(self) -> None:
        fixtures = (
            {
                "kind": "box",
                "dimensions": {"size_xyz_mm": [4.0, 4.0, 4.0]},
                "placement": {"base_center_xyz_mm": [1.0, 2.0, 3.0]},
            },
            {
                "kind": "tube",
                "dimensions": {"height_mm": 4.0},
                "start_xyz_mm": [0.0, 0.0, 0.0],
                "placement": {"base_center_xyz_mm": [1.0, 2.0, 3.0]},
            },
            {
                "kind": "cylinder",
                "dimensions": {"height_mm": 4.0},
                "placement": {
                    "base_center_xyz_mm": [1.0, 2.0, 3.0],
                    "center_xyz_mm": [1.0, 2.0, 5.0],
                },
            },
        )
        for primitive in fixtures:
            with self.subTest(kind=primitive["kind"]):
                before = _plan_step(
                    Operation.BOOLEAN_ADD.value,
                    {"tool_primitive": primitive},
                    kind="solid",
                )

                result = normalize_plan_payload(
                    before,
                    self.snapshot,
                    catalog=CAPABILITY_REGISTRY,
                )

                self.assertEqual(result.payload, before)
                self.assertEqual(result.normalizations, ())


if __name__ == "__main__":
    unittest.main()
