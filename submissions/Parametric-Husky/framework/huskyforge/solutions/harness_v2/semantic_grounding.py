"""Source-only capability and instruction grounding for semantic plans.

This module intentionally accepts only the natural-language instruction, the
compact source feature catalog, and the controller-owned parameter ledger.  It
has no experiment ID, split, baseline, candidate, target, or evaluator input.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .hashing import sha256_json, sha256_text
from .plan_ranker import (
    FeatureCapability,
    FeatureGrounding,
    GroundedEvidence,
    RankingContext,
)
from .request_parameters import ParameterExtraction
from .semantic_ir import (
    ContainmentMode,
    MaterialMode,
    ProfileTransition,
    ReferencePlacement,
    TopologyClass,
)


_KIND_CAPABILITIES: dict[str, frozenset[FeatureCapability]] = {
    "capsule_slot": frozenset(
        {FeatureCapability.PROFILE, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "paired_floor_pocket": frozenset(
        {FeatureCapability.PROFILE, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "through_hole": frozenset(
        {
            FeatureCapability.EDGE_BOUNDARY,
            FeatureCapability.PROFILE,
            FeatureCapability.AXIS,
            FeatureCapability.RIM_PAIR,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "exterior_cylinder": frozenset(
        {
            FeatureCapability.AXIS,
            FeatureCapability.RIM_PAIR,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "long_pin": frozenset(
        {
            FeatureCapability.AXIS,
            FeatureCapability.FEATURE_ENVELOPE,
            FeatureCapability.COMPONENT_ENVELOPE,
        }
    ),
    "clevis_gap": frozenset(
        {
            FeatureCapability.PROFILE,
            FeatureCapability.AXIS,
            FeatureCapability.INTERFACE_PAIR,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "lowered_plateau": frozenset(
        {
            FeatureCapability.COPYABLE_FEATURE,
            FeatureCapability.TEXT_SUPPORT,
            FeatureCapability.OPPOSITE_HOST_SIDE,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    # E28 generic source datums.  These capabilities describe what the
    # observed B-rep entity can safely reference; they do not imply that any
    # particular edit should be performed.
    "planar_face_datum": frozenset(
        {
            FeatureCapability.PROFILE,
            FeatureCapability.AXIS,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "analytic_axis_datum": frozenset(
        {FeatureCapability.AXIS, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "analytic_rim_datum": frozenset(
        {
            FeatureCapability.EDGE_BOUNDARY,
            FeatureCapability.AXIS,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "edge_chain_datum": frozenset(
        {FeatureCapability.EDGE_BOUNDARY, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "closed_outer_profile_datum": frozenset(
        {FeatureCapability.PROFILE, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "repeated_feature_group_datum": frozenset(
        {
            FeatureCapability.COPYABLE_FEATURE,
            FeatureCapability.FEATURE_ENVELOPE,
        }
    ),
    "repeated_component_group_datum": frozenset(
        {
            FeatureCapability.COPYABLE_FEATURE,
            FeatureCapability.COMPONENT_ENVELOPE,
        }
    ),
    "spatial_center_datum": frozenset(
        {FeatureCapability.AXIS, FeatureCapability.FEATURE_ENVELOPE}
    ),
    "intrinsic_extremum_datum": frozenset(
        {FeatureCapability.AXIS, FeatureCapability.FEATURE_ENVELOPE}
    ),
}

_INTRINSIC_SOURCE_DATUM_KINDS = frozenset(
    {"spatial_center_datum", "intrinsic_extremum_datum"}
)


@dataclass(frozen=True)
class SemanticGroundingBundle:
    context: RankingContext
    feature_catalog: tuple[dict[str, Any], ...]
    selection_provenance: dict[str, Any]
    critical_issues: tuple[str, ...]
    instruction_sha256: str


def _rounded(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _rounded(item) for key, item in sorted(value.items())}
    return value


def _equivalence_signature(feature: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(feature.get("kind", ""))
    generic_signature = feature.get("equivalence_signature")
    if isinstance(generic_signature, Mapping):
        return {
            "kind": kind,
            "signature": _rounded(dict(generic_signature)),
        }
    common_keys = (
        "diameter_mm",
        "axial_length_mm",
        "shaft_diameter_mm",
        "shaft_radius_mm",
        "axis_name",
        "through_axis",
        "gap_width_mm",
        "hole_diameter_mm",
        "profile_edge_signature",
    )
    return {
        "kind": kind,
        "dimensions": {
            key: _rounded(feature[key]) for key in common_keys if key in feature
        },
    }


def feature_groundings(
    features: Iterable[Mapping[str, Any]],
) -> tuple[FeatureGrounding, ...]:
    result: list[FeatureGrounding] = []
    for feature in features:
        feature_id = feature.get("feature_id")
        kind = str(feature.get("kind", ""))
        capabilities = _KIND_CAPABILITIES.get(kind)
        if not isinstance(feature_id, str) or not feature_id or not capabilities:
            continue
        equivalence_group = "eq_" + sha256_json(_equivalence_signature(feature))[:16]
        result.append(
            FeatureGrounding(
                feature_id=feature_id,
                capabilities=capabilities,
                equivalence_group_id=equivalence_group,
            )
        )
    return tuple(sorted(result, key=lambda item: item.feature_id))


def semantic_feature_catalog(
    features: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    raw = {
        str(feature.get("feature_id")): feature
        for feature in features
        if isinstance(feature.get("feature_id"), str)
    }
    return tuple(
        {
            "feature_id": grounding.feature_id,
            "kind": str(raw[grounding.feature_id].get("kind")),
            "capabilities": sorted(item.value for item in grounding.capabilities),
            "equivalence_group_id": grounding.equivalence_group_id,
        }
        for grounding in feature_groundings(raw.values())
    )


def _matches(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


def _grounded_kinds(instruction: str) -> frozenset[str]:
    kinds: set[str] = set()
    if _matches(instruction, r"\bslot(?:s)?\b"):
        kinds.update({"capsule_slot", "paired_floor_pocket"})
    if _matches(instruction, r"\b(?:hole|holes|bore|bores)\b"):
        kinds.add("through_hole")
    if _matches(instruction, r"\b(?:pin|pins|shaft|shafts)\b"):
        kinds.update({"long_pin", "exterior_cylinder"})
    if _matches(instruction, r"\b(?:rib|ribs|support|gusset|gussets)\b"):
        kinds.add("clevis_gap")
    if _matches(instruction, r"\b(?:connect|connecting|connector|groove|grooves)\b"):
        kinds.add("clevis_gap")
    if _matches(
        instruction,
        r"\b(?:plateau|plateaus|text|emboss|embossed|symmetr(?:y|ical)|mirror)\b",
    ):
        kinds.add("lowered_plateau")
    if _matches(instruction, r"\b(?:cylinder|cylindrical|bearing|port|ports)\b"):
        kinds.add("exterior_cylinder")
    if _matches(
        instruction,
        r"\b(?:face|faces|surface|surfaces|plane|planes|top|bottom|side|host)\b",
    ):
        kinds.add("planar_face_datum")
    if _matches(instruction, r"\b(?:boss|bosses)\b") or (
        _matches(instruction, r"\b(?:add|adds|create|creates)\b")
        and _matches(instruction, r"\bon\s+(?:the\s+)?selected\s+axis\b")
    ):
        # A plane's oriented normal is a valid source-owned axis for additive
        # cylinders/profiles; this does not synthesize a free coordinate axis.
        kinds.add("planar_face_datum")
    if _matches(
        instruction,
        r"\b(?:axis|axes|axial|cylinder|cylinders|cylindrical|shaft|shafts|"
        r"pin|pins|hole|holes|bore|bores|port|ports|flange|flanges)\b",
    ):
        kinds.add("analytic_axis_datum")
    if _matches(
        instruction,
        r"\b(?:rim|rims|circular\s+edge|circular\s+edges|ellipse|elliptic|"
        r"circumference|hole\s+edge|hole\s+edges)\b",
    ):
        kinds.add("analytic_rim_datum")
    if _matches(
        instruction,
        r"\b(?:edge|edges|edge\s+chain|edge\s+chains|fillet|fillets|"
        r"chamfer|chamfers|round\s+edge|round\s+edges)\b",
    ):
        kinds.add("edge_chain_datum")
    if _matches(
        instruction,
        r"\b(?:profile|profiles|outline|outlines|outer\s+boundary|"
        r"opening|openings|cutout|cutouts|pocket|pockets|slot|slots|"
        r"rectangle|rectangles)\b",
    ):
        kinds.add("closed_outer_profile_datum")
    if _matches(
        instruction,
        r"\b(?:pattern|patterns|array|arrays|repeat|repeated|copy|copies|"
        r"duplicate|duplicates|instance|instances|feature|features|button|buttons|blade|blades)\b",
    ):
        kinds.add("repeated_feature_group_datum")
    if _matches(
        instruction,
        r"\b(?:components|component\s+group|component\s+groups|bodies|solids)\b",
    ):
        kinds.add("repeated_component_group_datum")
    if _matches(
        instruction,
        r"\b(?:center|centre|centroid|middle|origin)\b",
    ):
        kinds.add("spatial_center_datum")
    if _matches(
        instruction,
        r"\b(?:extremum|extrema|extreme|end|ends|tip|tips|principal\s+axis)\b",
    ):
        kinds.add("intrinsic_extremum_datum")
    return frozenset(kinds)


def _selectable_kinds(
    instruction: str, grounded_kinds: frozenset[str]
) -> frozenset[str]:
    """Narrow overlapping detector classes only from explicit geometric nouns.

    Generic datums deliberately overlap legacy feature detectors.  A circular
    rim, for example, is also an edge-chain atom.  These closed noun forms make
    that semantic type explicit; all other overlaps remain ambiguous.
    """

    preferred: frozenset[str] | None = None
    if _matches(instruction, r"\b(?:hole\s+edges|both\s+(?:hole\s+)?rims)\b"):
        preferred = frozenset({"through_hole"})
    elif _matches(instruction, r"\b(?:circular\s+)?rims?\b"):
        preferred = frozenset({"analytic_rim_datum"})
    elif _matches(instruction, r"\b(?:straight|linear)\s+edges?\b"):
        preferred = frozenset({"edge_chain_datum"})
    elif _matches(instruction, r"\b(?:planar|flat)\s+(?:face|surface)\b"):
        preferred = frozenset({"planar_face_datum"})
    elif _matches(instruction, r"\b(?:cylindrical|analytic)\s+axis\b"):
        preferred = frozenset({"analytic_axis_datum"})
    elif _matches(instruction, r"\b(?:head|heads|both ends)\b"):
        preferred = frozenset({"long_pin"})
    elif _matches(instruction, r"\b(?:connecting|connector|groove|grooves)\b"):
        preferred = frozenset({"clevis_gap"})

    if preferred is None:
        return grounded_kinds
    narrowed = grounded_kinds & preferred
    return narrowed or grounded_kinds


def grounded_selectable_feature_kinds(instruction: str) -> tuple[str, ...]:
    """Expose the request-derived detector kinds needed during compaction."""

    kinds = _selectable_kinds(instruction, _grounded_kinds(instruction))
    return tuple(sorted(kinds - _INTRINSIC_SOURCE_DATUM_KINDS))


def _feature_measure(
    features: tuple[Mapping[str, Any], ...],
) -> tuple[str, tuple[float, ...]] | None:
    """Return one shared, source-owned scalar suitable for a strict superlative."""

    for key in (
        "diameter_mm",
        "radius_mm",
        "area_mm2",
        "length_mm",
        "axial_length_mm",
        "solid_volume_mm3",
        "volume_mm3",
    ):
        values: list[float] = []
        for feature in features:
            value = feature.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                break
            numeric = float(value)
            if not math.isfinite(numeric):
                break
            values.append(numeric)
        else:
            return key, tuple(values)
    return None


def _feature_scope_grounding(
    instruction: str,
    features: tuple[FeatureGrounding, ...],
    raw_features: Iterable[Mapping[str, Any]],
) -> tuple[tuple[frozenset[str], ...], dict[str, Any]]:
    grounded_kinds = _grounded_kinds(instruction)
    kinds = _selectable_kinds(instruction, grounded_kinds)
    raw_by_id = {
        str(feature.get("feature_id")): dict(feature)
        for feature in raw_features
        if isinstance(feature.get("feature_id"), str)
    }
    reference_only_datum_ids = tuple(
        sorted(
            feature_id
            for feature_id, feature in raw_by_id.items()
            if str(feature.get("kind", "")) in _INTRINSIC_SOURCE_DATUM_KINDS
            and str(feature.get("kind", "")) in kinds
        )
    )
    matched = tuple(
        item
        for item in features
        if str(raw_by_id.get(item.feature_id, {}).get("kind", "")) in kinds
        and str(raw_by_id.get(item.feature_id, {}).get("kind", ""))
        not in _INTRINSIC_SOURCE_DATUM_KINDS
    )
    eligible_ids = tuple(item.feature_id for item in matched)
    if not matched:
        return (), {
            "status": "unresolved",
            "rule": "no_supported_candidate",
            "grounded_kinds": sorted(grounded_kinds),
            "selectable_kinds": sorted(kinds),
            "eligible_feature_ids": [],
            "resolved_scope": None,
            "reference_only_source_datum_ids": list(reference_only_datum_ids),
            "evidence": {
                "grounded_kinds": sorted(grounded_kinds),
                "selectable_kinds": sorted(kinds),
            },
        }

    if len(matched) == 1:
        scope = frozenset({matched[0].feature_id})
        return (scope,), {
            "status": "resolved",
            "rule": "unique_single_candidate",
            "grounded_kinds": sorted(grounded_kinds),
            "selectable_kinds": sorted(kinds),
            "eligible_feature_ids": list(eligible_ids),
            "resolved_scope": sorted(scope),
            "reference_only_source_datum_ids": list(reference_only_datum_ids),
            "evidence": {"candidate_count": 1},
        }

    universal = _matches(instruction, r"\b(?:all|every|each)\b")
    both = _matches(instruction, r"\bboth\b")
    if universal or (both and len(matched) == 2):
        scope = frozenset(eligible_ids)
        return (scope,), {
            "status": "resolved",
            "rule": "explicit_complete_domain",
            "grounded_kinds": sorted(grounded_kinds),
            "selectable_kinds": sorted(kinds),
            "eligible_feature_ids": list(eligible_ids),
            "resolved_scope": sorted(scope),
            "reference_only_source_datum_ids": list(reference_only_datum_ids),
            "evidence": {
                "quantifier": "both" if both and not universal else "universal",
                "candidate_count": len(matched),
            },
        }

    superlative_match = re.search(r"\b(?P<direction>largest|smallest)\b", instruction, re.I)
    if superlative_match is not None:
        raw_matched = tuple(raw_by_id[item.feature_id] for item in matched)
        measured = _feature_measure(raw_matched)
        if measured is not None:
            metric, values = measured
            direction = superlative_match.group("direction").lower()
            target = max(values) if direction == "largest" else min(values)
            scale = max((abs(value) for value in values), default=1.0)
            tolerance = max(1e-9, scale * 1e-9)
            winners = tuple(
                feature_id
                for feature_id, value in zip(eligible_ids, values, strict=True)
                if abs(value - target) <= tolerance
            )
            if len(winners) == 1:
                scope = frozenset(winners)
                return (scope,), {
                    "status": "resolved",
                    "rule": "strict_source_superlative",
                    "grounded_kinds": sorted(grounded_kinds),
                    "selectable_kinds": sorted(kinds),
                    "eligible_feature_ids": list(eligible_ids),
                    "resolved_scope": sorted(scope),
                    "reference_only_source_datum_ids": list(
                        reference_only_datum_ids
                    ),
                    "evidence": {
                        "direction": direction,
                        "metric": metric,
                        "values_by_feature_id": {
                            feature_id: value
                            for feature_id, value in zip(
                                eligible_ids, values, strict=True
                            )
                        },
                        "strict_winner_margin": min(
                            abs(target - value)
                            for feature_id, value in zip(
                                eligible_ids, values, strict=True
                            )
                            if feature_id != winners[0]
                        ),
                    },
                }

    scopes: set[frozenset[str]] = {
        frozenset(item.feature_id for item in matched)
    }
    by_group: dict[str, set[str]] = {}
    for item in matched:
        if item.equivalence_group_id is not None:
            by_group.setdefault(item.equivalence_group_id, set()).add(item.feature_id)
    scopes.update(frozenset(values) for values in by_group.values())
    # A singular request with multiple visually eligible entities is ambiguous;
    # preserve each singleton as a grounded alternative instead of guessing.
    ordinary_plural = _matches(
        instruction,
        r"\b(?:several|multiple|holes|pins|shafts|ribs|grooves|ports|buttons|blades|rims|edges|faces)\b",
    )
    if not ordinary_plural:
        scopes.clear()
        scopes.update(frozenset({item.feature_id}) for item in matched)
    ordered_scopes = tuple(
        sorted(scopes, key=lambda scope: (len(scope), tuple(sorted(scope))))
    )
    return ordered_scopes, {
        "status": "ambiguous",
        "rule": "alternative_scopes",
        "grounded_kinds": sorted(grounded_kinds),
        "selectable_kinds": sorted(kinds),
        "eligible_feature_ids": list(eligible_ids),
        "resolved_scope": None,
        "reference_only_source_datum_ids": list(reference_only_datum_ids),
        "evidence": {
            "candidate_count": len(matched),
            "ordinary_plural": ordinary_plural,
            "alternative_scopes": [sorted(scope) for scope in ordered_scopes],
            "superlative_tie_or_unavailable": superlative_match is not None,
        },
    }


def _material_modes(instruction: str) -> frozenset[MaterialMode]:
    result: set[MaterialMode] = set()
    if _matches(
        instruction,
        r"\b(?:add|adds|added|adding|addition|additions|apply|applies|create|"
        r"creates|created|insert|inserts|emboss|embossed|extend|extends|"
        r"attach|attaches|copy|copies|duplicate|duplicates|mirror|raise|raised)\b",
    ):
        result.add(MaterialMode.ADD)
    if _matches(
        instruction,
        r"\b(?:cut|cuts|cutting|remove|removes|removed|removal|removals|"
        r"subtract|subtracts|opening|openings|cutout|cutouts|pocket|pockets|"
        r"bore|bores|hole|holes|through|chamfer|chamfers|fillet|fillets|"
        r"lowered|recess|recesses)\b|\bround(?:s|ed|ing)?\s+(?:edge|edges|corner|corners)\b",
    ):
        result.add(MaterialMode.CUT)
    # Repeating a subtractive local feature remains subtractive.  In this
    # construction "create" describes the repetition, not additive polarity.
    if _matches(
        instruction,
        r"\b(?:copy|copies|pattern|patterns|array|arrays|repeat|instances)\b",
    ) and _matches(
        instruction,
        r"\b(?:hole|holes|bore|bores|opening|openings|cutout|cutouts|pocket|pockets)\b",
    ):
        result.discard(MaterialMode.ADD)
    return frozenset(result)


def _topologies(instruction: str) -> frozenset[TopologyClass]:
    supported_operation = _matches(
        instruction,
        r"\b(?:add|adds|adding|create|creates|cut|cuts|remove|removes|bore|"
        r"chamfer|fillet|round|copy|copies|duplicate|pattern|array|repeat|"
        r"mirror|emboss|raise|lower|recess|connect)\b",
    )
    unsupported_operation = _matches(
        instruction,
        r"\b(?:move|moves|translate|rotate|scale|rescale|resize|draft|replace)\b",
    )
    if unsupported_operation and not supported_operation:
        return frozenset()

    result: set[TopologyClass] = set()
    rounded_profile = _matches(
        instruction,
        r"\brounded[- ]?(?:rectang(?:le|les|ular)|boss|profile|pocket)\b",
    )
    edge_intent = _matches(
        instruction,
        r"\b(?:chamfer|chamfers|fillet|fillets)\b|\bround(?:s|ed|ing)?\s+(?:edge|edges|corner|corners)\b",
    ) or (_matches(instruction, r"\b(?:radius|radii)\b") and not rounded_profile)
    copy_intent = _matches(
        instruction,
        r"\b(?:copy|copies|copied|duplicate|duplicates|pattern|patterns|array|"
        r"arrays|repeat|repeated|mirror|mirrors|symmetr(?:y|ical)|instances)\b",
    )
    text_intent = _matches(
        instruction, r"\b(?:text|emboss|embossed|label|lettering)\b"
    )
    multi_operation = _matches(
        instruction,
        r"\b(?:then|also|in addition|as well as)\b|\band\s+(?:add|cut|remove|"
        r"chamfer|fillet|round|copy|mirror|emboss|raise|lower|recess)\b",
    )

    # For a single operation, the edit verb owns topology and object nouns only
    # identify its source scope.  This prevents "chamfer a hole" from becoming
    # an ambiguous choice between an edge transition and a new cylindrical cut.
    if not multi_operation:
        if edge_intent:
            return frozenset({TopologyClass.EDGE_TRANSITION})
        if copy_intent:
            return frozenset({TopologyClass.FEATURE_COPY})
        if text_intent:
            return frozenset({TopologyClass.TEXT_RELIEF})

    if edge_intent:
        result.add(TopologyClass.EDGE_TRANSITION)
    if _matches(
        instruction,
        r"\b(?:slot|slots|rib|ribs|support|supports|gusset|gussets|cutout|"
        r"cutouts|opening|openings|profile|profiles|pocket|pockets|boss|bosses|"
        r"rectangle|rectangles|rectangular)\b",
    ):
        result.add(TopologyClass.PROFILE_SWEEP)
    if _matches(
        instruction,
        r"\b(?:pin|pins|shaft|shafts|cylinder|cylinders|cylindrical|hole|holes|"
        r"bore|bores|groove|grooves|connector|connectors|flange|flanges|port|ports)\b",
    ):
        result.add(TopologyClass.AXISYMMETRIC_PROFILE)
    if copy_intent or _matches(instruction, r"\b(?:blade|blades|button|buttons)\b"):
        result.add(TopologyClass.FEATURE_COPY)
    if text_intent:
        result.add(TopologyClass.TEXT_RELIEF)
    return frozenset(result)


def _placements(instruction: str) -> frozenset[ReferencePlacement]:
    edge_intent = _matches(
        instruction,
        r"\b(?:chamfer|chamfers|fillet|fillets)\b|\bround(?:s|ed|ing)?\s+(?:edge|edges|corner|corners)\b",
    )
    multi_operation = _matches(
        instruction,
        r"\b(?:then|also|in addition|as well as)\b|\band\s+(?:add|cut|remove|"
        r"chamfer|fillet|round|copy|mirror|emboss|raise|lower|recess)\b",
    )
    if edge_intent and not multi_operation:
        if _matches(
            instruction,
            r"\b(?:selected|single|one|outer|inner|largest|smallest)\s+(?:circular\s+)?(?:rim|edge)\b",
        ):
            return frozenset({ReferencePlacement.ONE_RIM})
        if _matches(
            instruction,
            r"\b(?:both\s+(?:rims|edges)|hole\s+edges|rims)\b",
        ):
            return frozenset({ReferencePlacement.BOTH_RIMS})
        return frozenset()

    result: set[ReferencePlacement] = set()
    through_all = _matches(
        instruction, r"\b(?:through|through-all|complete body|entire body)\b"
    )
    if through_all:
        result.add(ReferencePlacement.THROUGH_ALL)
    if _matches(
        instruction,
        r"\b(?:both\s+(?:rims|edges)|hole\s+edges|rims|edges)\b",
    ):
        result.add(ReferencePlacement.BOTH_RIMS)
    if _matches(
        instruction,
        r"\b(?:selected|single|one|outer|inner)\s+(?:rim|edge)\b",
    ):
        result.add(ReferencePlacement.ONE_RIM)
    if _matches(instruction, r"\b(?:rib|support|gusset)\b"):
        explicit_symmetric = _matches(
            instruction, r"\b(?:symmetric|symmetrical|paired|pair)\b"
        )
        explicit_between = _matches(
            instruction, r"\bbetween\s+(?:the\s+)?(?:selected\s+)?interfaces?\b"
        )
        if explicit_symmetric:
            result.add(ReferencePlacement.SYMMETRIC_PAIR)
        elif explicit_between:
            result.add(ReferencePlacement.BETWEEN_INTERFACES)
        else:
            # Vague support language remains unresolved rather than gaining an
            # invented orientation or symmetry assumption.
            result.update(
                {
                    ReferencePlacement.BETWEEN_INTERFACES,
                    ReferencePlacement.SYMMETRIC_PAIR,
                }
            )
    if _matches(instruction, r"\b(?:head|heads|both ends|prevent.*slipping)\b"):
        result.add(ReferencePlacement.BOTH_ENDS)
    if _matches(
        instruction,
        r"\b(?:connecting|connector|connectors|groove|grooves|shaft|shafts|"
        r"cylinder|cylinders|pin|pins|port|ports|selected\s+axis|"
        r"around\s+the\s+selected\s+axis|along\s+the\s+selected\s+datum)\b",
    ):
        result.add(ReferencePlacement.AXIS_SPAN)
    if _matches(instruction, r"\b(?:opposite|bottom|mirror|symmetr(?:y|ical))\b"):
        result.add(ReferencePlacement.OPPOSITE_HOST_SIDE)
    if _matches(instruction, r"\b(?:text|emboss|embossed|on (?:the )?(?:top|face))\b"):
        result.add(ReferencePlacement.ON_FACE)
    if _matches(
        instruction,
        r"\b(?:add|adds|create|creates|attach|raise|raised)\b",
    ) and _matches(
        instruction,
        r"\b(?:on|from|onto)\s+(?:the\s+)?(?:selected\s+)?(?:face|surface|interface|axis)\b|\bboss\b",
    ):
        result.add(ReferencePlacement.OUTWARD_FROM_DATUM)
    if _matches(
        instruction,
        r"\b(?:cut|cuts|remove|removes|bore|bores|pocket|pockets)\b",
    ) and _matches(
        instruction,
        r"\b(?:on|from|into|through)\s+(?:the\s+)?(?:selected\s+)?(?:face|surface|interface|host)\b|\bdeep\b",
    ):
        result.add(ReferencePlacement.INTO_HOST)

    if not multi_operation:
        if through_all:
            return frozenset({ReferencePlacement.THROUGH_ALL})
        if _matches(instruction, r"\b(?:text|emboss|embossed|label|lettering)\b"):
            return frozenset(
                {ReferencePlacement.ON_FACE}
                if ReferencePlacement.ON_FACE in result
                else set()
            )
        if _matches(
            instruction,
            r"\b(?:copy|copies|duplicate|duplicates|pattern|patterns|array|arrays|repeat|instances)\b",
        ) and ReferencePlacement.AXIS_SPAN in result:
            return frozenset({ReferencePlacement.AXIS_SPAN})
        for placement in (
            ReferencePlacement.BOTH_ENDS,
            ReferencePlacement.OPPOSITE_HOST_SIDE,
            ReferencePlacement.OUTWARD_FROM_DATUM,
            ReferencePlacement.INTO_HOST,
        ):
            if placement in result:
                return frozenset({placement})
    return frozenset(result)


def _transitions(instruction: str) -> frozenset[ProfileTransition]:
    rounded_profile = _matches(
        instruction,
        r"\brounded[- ]?(?:rectang(?:le|les|ular)|boss|profile|pocket)\b",
    )
    chamfer = _matches(instruction, r"\bchamfers?\b")
    fillet = _matches(
        instruction,
        r"\b(?:fillets?|radii|radius|round(?:s|ed|ing)?\s+(?:edge|edges|corner|corners))\b",
    ) and not rounded_profile
    rectangular = _matches(
        instruction,
        r"\b(?:rectang(?:le|les|ular)|rectangular\s+(?:profile|boss|pocket))\b",
    )
    circular = _matches(
        instruction,
        r"\b(?:circle|circular|cylinder|cylinders|cylindrical|pin|pins|hole|holes|bore|bores|port|ports)\b",
    )
    tapered = _matches(
        instruction, r"\b(?:taper|tapered|conical|sharp|triangle|triangular)\b"
    )
    grooved = _matches(instruction, r"\b(?:groove|grooves|grooved)\b")
    copied = _matches(
        instruction,
        r"\b(?:copy|copies|duplicate|duplicates|pattern|patterns|array|arrays|"
        r"repeat|instance|instances|mirror|symmetr(?:y|ical))\b",
    )
    text_relief = _matches(
        instruction, r"\b(?:text|emboss|embossed|label|lettering)\b"
    )
    explicit_none = _matches(
        instruction,
        r"\b(?:straight|plain|no taper|slot|slots)\b",
    )
    multi_operation = _matches(
        instruction,
        r"\b(?:then|also|in addition|as well as)\b|\band\s+(?:add|cut|remove|"
        r"chamfer|fillet|round|copy|mirror|emboss|raise|lower|recess)\b",
    )

    if not multi_operation:
        if chamfer or fillet:
            return frozenset(
                transition
                for present, transition in (
                    (chamfer, ProfileTransition.CHAMFER),
                    (fillet, ProfileTransition.FILLET),
                )
                if present
            )
        if copied:
            return frozenset({ProfileTransition.COPY})
        if text_relief:
            return frozenset({ProfileTransition.NONE})
        if rounded_profile:
            return frozenset({ProfileTransition.ROUNDED_RECTANGULAR})
        if tapered:
            return frozenset({ProfileTransition.TAPERED})
        if grooved:
            return frozenset({ProfileTransition.GROOVED})

    result: set[ProfileTransition] = set()
    for present, transition in (
        (chamfer, ProfileTransition.CHAMFER),
        (fillet, ProfileTransition.FILLET),
        (rounded_profile, ProfileTransition.ROUNDED_RECTANGULAR),
        (rectangular and not rounded_profile, ProfileTransition.RECTANGULAR),
        (circular, ProfileTransition.CIRCULAR),
        (tapered, ProfileTransition.TAPERED),
        (grooved, ProfileTransition.GROOVED),
        (copied, ProfileTransition.COPY),
        (text_relief or explicit_none, ProfileTransition.NONE),
    ):
        if present:
            result.add(transition)
    return frozenset(result)


def _containment_modes(instruction: str) -> frozenset[ContainmentMode]:
    result = {ContainmentMode.FEATURE_ENVELOPE}
    if _matches(instruction, r"\b(?:component|pin|pins|shaft|shafts)\b"):
        result.add(ContainmentMode.SELECTED_COMPONENTS)
    if _matches(
        instruction,
        r"\b(?:not sticking out|within|inside|opposite|bottom|mirror|symmetr(?:y|ical))\b",
    ):
        result.add(ContainmentMode.HOST_BBOX)
    return frozenset(result)


def build_semantic_grounding(
    instruction: str,
    source_features: Iterable[Mapping[str, Any]],
    parameters: ParameterExtraction,
) -> SemanticGroundingBundle:
    raw_features = tuple(dict(feature) for feature in source_features)
    grounded_features = feature_groundings(raw_features)
    intrinsic_datum_ids = {
        str(feature["feature_id"])
        for feature in raw_features
        if feature.get("kind") in _INTRINSIC_SOURCE_DATUM_KINDS
        and isinstance(feature.get("feature_id"), str)
        and feature["feature_id"]
    }
    parameter_ids = parameters.parameter_ids
    issues = [
        f"unresolved_request_literal:{item.source_start}:{item.source_end}:{item.reason}"
        for item in parameters.unresolved_literals
    ]
    if not grounded_features:
        issues.append("no_supported_source_feature_capabilities")
    feature_scopes, selection_provenance = _feature_scope_grounding(
        instruction, grounded_features, raw_features
    )
    evidence = GroundedEvidence(
        feature_scopes=feature_scopes,
        material_modes=_material_modes(instruction),
        topology_classes=_topologies(instruction),
        reference_placements=_placements(instruction),
        profile_transitions=_transitions(instruction),
        containment_modes=_containment_modes(instruction),
        parameter_ids=parameter_ids,
    )
    return SemanticGroundingBundle(
        context=RankingContext(
            features=grounded_features,
            source_datum_ids=frozenset({"host_bbox", *intrinsic_datum_ids}),
            parameter_ids=parameter_ids,
            grounded_evidence=evidence,
            require_grounded_evidence=True,
        ),
        feature_catalog=semantic_feature_catalog(raw_features),
        selection_provenance=selection_provenance,
        critical_issues=tuple(sorted(issues)),
        instruction_sha256=sha256_text(instruction),
    )


def grounding_payload(value: SemanticGroundingBundle) -> dict[str, Any]:
    evidence = value.context.grounded_evidence
    return {
        "schema_version": "semantic-source-grounding-0.2",
        "instruction_sha256": value.instruction_sha256,
        "feature_catalog": list(value.feature_catalog),
        "source_datum_ids": sorted(value.context.source_datum_ids),
        "parameter_ids": sorted(value.context.parameter_ids),
        "selection_provenance": value.selection_provenance,
        "grounded_evidence": {
            "feature_scopes": [
                sorted(scope) for scope in evidence.feature_scopes
            ],
            "material_modes": sorted(item.value for item in evidence.material_modes),
            "topology_classes": sorted(
                item.value for item in evidence.topology_classes
            ),
            "reference_placements": sorted(
                item.value for item in evidence.reference_placements
            ),
            "profile_transitions": sorted(
                item.value for item in evidence.profile_transitions
            ),
            "containment_modes": sorted(
                item.value for item in evidence.containment_modes
            ),
            "parameter_ids": sorted(evidence.parameter_ids),
        },
        "critical_issues": list(value.critical_issues),
    }


__all__ = [
    "SemanticGroundingBundle",
    "build_semantic_grounding",
    "feature_groundings",
    "grounded_selectable_feature_kinds",
    "grounding_payload",
    "semantic_feature_catalog",
]
