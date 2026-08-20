"""Deterministic source-side graph and binding core for Datum Arena.

The module is deliberately downstream of the canonical geometry-datum detector.
It accepts only source-observation records and a small declarative constraint IR.
It has no instruction/request identifier, experiment split, target, evaluator,
provider, or candidate-geometry input.  The resulting graph can therefore be
constructed before any model call and safely reused by a visual discriminator.

Three rules are intentionally conservative:

* geometric relations are emitted only when source measurements establish them;
* scalar ranks retain tolerance ties as bands instead of inventing an ordering;
* a unique grounding is returned only when exactly one complete binding survives.

The atlas object is a renderer-neutral packet.  It names bounded source labels,
anchors, glyphs, and camera requests, but does not render or infer pixels itself.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Iterable, Mapping, Sequence

from .features import CANONICAL_GEOMETRY_DATUM_KINDS
from .hashing import canonical_json, sha256_json
from .semantic_ir import (
    CardinalityMode as SemanticCardinalityMode,
    Containment,
    ContainmentMode as SemanticContainmentMode,
    EditStep,
    MaterialMode as SemanticMaterialMode,
    PlanHypothesis,
    ProfileTransition as SemanticProfileTransition,
    Reference,
    ReferenceKind as SemanticReferenceKind,
    ReferencePlacement as SemanticReferencePlacement,
    Selection,
    TopologyClass as SemanticTopologyClass,
    plan_payload,
    plan_sha256,
)


DATUM_GRAPH_CONTRACT = "datum_arena_source_graph_v1"
VISUAL_ATLAS_CONTRACT = "datum_arena_visual_atlas_v1"
CONSTRAINT_IR_CONTRACT = "datum_arena_constraint_ir_v1"
GROUNDING_CONTRACT = "datum_arena_source_grounding_v1"
CANONICAL_PLAN_CONTRACT = "datum_arena_canonical_plan_candidate_v1"
SOURCE_RECORD_SCHEMA_CONTRACT = "datum_arena_source_record_schema_v1"

MAX_GRAPH_NODES = 160
MAX_GRAPH_RELATIONS = 16_384
MAX_ATLAS_LABELS = 64
MAX_BINDINGS = 16
MAX_ROLE_OPTIONS = 512
MAX_SELECTOR_COUNT = 4
MAX_FULL_BINDING_SEARCH_SPACE = 100_000
MAX_SOURCE_RECORD_BYTES = 65_536

_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_CAPABILITY_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_METRIC_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_KIND_ORDER = {
    kind: index for index, kind in enumerate(CANONICAL_GEOMETRY_DATUM_KINDS)
}

_METRIC_FIELDS: tuple[str, ...] = (
    "area_mm2",
    "length_mm",
    "perimeter_mm",
    "radius_mm",
    "diameter_mm",
    "major_radius_mm",
    "minor_radius_mm",
    "axial_length_mm",
    "extent_mm",
    "principal_moment_mm5",
    "member_count",
)

_ALLOWED_RANK_METRICS: dict[str, frozenset[str]] = {
    "planar_face_datum": frozenset({"area_mm2"}),
    "analytic_axis_datum": frozenset(
        {"radius_mm", "diameter_mm", "axial_length_mm"}
    ),
    "analytic_rim_datum": frozenset(
        {"radius_mm", "diameter_mm", "major_radius_mm", "minor_radius_mm"}
    ),
    "edge_chain_datum": frozenset({"length_mm", "perimeter_mm"}),
    "closed_outer_profile_datum": frozenset(
        {"area_mm2", "perimeter_mm"}
    ),
    "repeated_feature_group_datum": frozenset({"member_count"}),
    "repeated_component_group_datum": frozenset({"member_count"}),
    "spatial_center_datum": frozenset(),
    "intrinsic_extremum_datum": frozenset(
        {"extent_mm", "principal_moment_mm5"}
    ),
}

_METRIC_UNITS = {
    "area_mm2": "mm2",
    "length_mm": "mm",
    "perimeter_mm": "mm",
    "radius_mm": "mm",
    "diameter_mm": "mm",
    "major_radius_mm": "mm",
    "minor_radius_mm": "mm",
    "axial_length_mm": "mm",
    "extent_mm": "mm",
    "principal_moment_mm5": "mm5",
    "member_count": "count",
}

_ALLOWED_OPEN_DEFAULTS: dict[str, frozenset[tuple[str, ...]]] = {
    "profile_transition": frozenset({("none",)}),
    "axis_polarity": frozenset({("not_applicable",), ("unoriented",)}),
    "parameter_binding": frozenset({("none",)}),
    "units": frozenset({("none",)}),
}


_SOURCE_RECORD_COMMON_FIELDS = frozenset(
    {
        "feature_id",
        "kind",
        "capabilities",
        "datum_family",
        "localization_basis",
        "equivalence_signature",
    }
)

# This is an intentionally frozen detector boundary.  A canonical record may
# omit detector fields (synthetic fixtures do), but it may not add fields.  The
# graph persists only the much smaller projection declared below, so unused
# observer metadata cannot become an instruction/target side channel.
_SOURCE_RECORD_FIELDS_BY_KIND: dict[str, frozenset[str]] = {
    "planar_face_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "source_face_id",
            "face_id",
            "origin_mm",
            "center_mm",
            "normal",
            "plane_offset_mm",
            "area_mm2",
            "bounding_box_mm",
            "source_edge_ids",
            "outer_edge_ids",
            "inner_edge_ids",
            "u_direction",
            "v_direction",
            "u_extent_mm",
            "v_extent_mm",
            "local_frame",
        }
    ),
    "analytic_axis_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "axis_source",
            "source_surface_type",
            "source_face_ids",
            "face_id",
            "center_mm",
            "radius_mm",
            "diameter_mm",
            "axis_direction",
            "axis",
            "axis_orientation",
            "axis_origin_mm",
            "extent_interval_mm",
            "axis_endpoints_mm",
            "axial_length_mm",
            "angular_span_degrees",
            "complete",
            "boundary_edge_ids",
            "rim_edge_ids",
            "endpoint_interfaces",
            "adjacent_face_ids",
            "bounding_box_mm",
        }
    ),
    "analytic_rim_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "rim_curve",
            "curve_subtype",
            "source_edge_ids",
            "edge_id",
            "curve_type",
            "center_mm",
            "normal",
            "normal_orientation",
            "axis",
            "axis_orientation",
            "angular_span_degrees",
            "closed",
            "endpoint_pair_mm",
            "adjacent_face_ids",
            "adjacent_planar_faces",
            "radius_mm",
            "diameter_mm",
            "major_radius_mm",
            "minor_radius_mm",
            "major_diameter_mm",
            "minor_diameter_mm",
            "host_face_id",
            "outward_normal",
        }
    ),
    "edge_chain_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "source_edge_ids",
            "source_face_ids",
            "host_face_ids",
            "boundary_role",
            "edge_ids",
            "edge_count",
            "curve_types",
            "curve_type",
            "chain_type",
            "closed",
            "length_mm",
            "perimeter_mm",
            "center_mm",
            "endpoint_pair_mm",
            "bounding_box_mm",
            "adjacent_face_ids",
            "direction",
            "direction_orientation",
        }
    ),
    "closed_outer_profile_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "source_face_id",
            "source_edge_ids",
            "host_face_id",
            "edge_ids",
            "edge_count",
            "curve_types",
            "closed",
            "area_mm2",
            "perimeter_mm",
            "center_mm",
            "normal",
            "local_frame",
            "bounding_box_mm",
        }
    ),
    "repeated_feature_group_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "member_kind",
            "member_feature_ids",
            "member_count",
            "member_centers_mm",
            "center_mm",
        }
    ),
    "repeated_component_group_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "member_component_ids",
            "member_count",
            "member_centers_mm",
            "member_bounding_boxes_mm",
            "center_mm",
        }
    ),
    "spatial_center_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "center_mm",
            "center_of_mass_mm",
            "bounding_box_center_mm",
            "bounding_box_mm",
        }
    ),
    "intrinsic_extremum_datum": _SOURCE_RECORD_COMMON_FIELDS
    | frozenset(
        {
            "origin_mm",
            "center_mm",
            "axis_direction",
            "axis_orientation",
            "extent_interval_mm",
            "support_endpoint_pair_mm",
            "extent_mm",
            "principal_moment_mm5",
            "moment_degenerate",
            "support_basis",
        }
    ),
}

_EQUIVALENCE_FIELDS_BY_KIND: dict[str, frozenset[str]] = {
    "planar_face_datum": frozenset(
        {
            "area_mm2",
            "outer_boundary_types",
            "outer_boundary_lengths_mm",
            "inner_wire_count",
        }
    ),
    "analytic_axis_datum": frozenset(
        {
            "radius_mm",
            "diameter_mm",
            "axial_length_mm",
            "length_mm",
            "angular_span_degrees",
            "boundary_curve_types",
        }
    ),
    "analytic_rim_datum": frozenset(
        {
            "curve_type",
            "curve",
            "major_radius_mm",
            "minor_radius_mm",
            "radius_mm",
            "angular_span_degrees",
        }
    ),
    "edge_chain_datum": frozenset(
        {
            "chain_type",
            "curve_types",
            "curve",
            "length_mm",
            "perimeter_mm",
            "closed",
            "boundary_role",
            "edge_lengths_mm",
        }
    ),
    "closed_outer_profile_datum": frozenset(
        {"area_mm2", "perimeter_mm", "curve_types", "edge_lengths_mm"}
    ),
    "repeated_feature_group_datum": frozenset({"member_kind"}),
    "repeated_component_group_datum": frozenset(
        {
            "volume_mm3",
            "area_mm2",
            "surface_types",
            "curve_types",
            "face_areas_mm2",
            "edge_lengths_mm",
        }
    ),
    "spatial_center_datum": frozenset(),
    "intrinsic_extremum_datum": frozenset(
        {
            "principal_moment",
            "principal_moment_mm5",
            "extent_mm",
            "moment_degenerate",
        }
    ),
}

_PROJECTED_SOURCE_FIELDS = frozenset(
    {
        "feature_id",
        "kind",
        "capabilities",
        "equivalence_signature",
        "center_mm",
        "origin_mm",
        "center_of_mass_mm",
        "support_endpoint_pair_mm",
        "endpoint_pair_mm",
        "axis_direction",
        "axis",
        "axis_origin_mm",
        "extent_interval_mm",
        "angular_span_degrees",
        "normal",
        "outward_normal",
        "direction",
        *_METRIC_FIELDS,
        "source_face_id",
        "face_id",
        "source_edge_id",
        "edge_id",
        "host_face_id",
        "source_face_ids",
        "source_edge_ids",
        "face_ids",
        "edge_ids",
        "host_face_ids",
        "member_kind",
        "member_feature_ids",
        "endpoint_interfaces",
        # Minimal source-only descriptors consumed by the frozen semantic
        # compiler.  These are already exact-schema detector fields; retaining
        # them avoids a second, unaudited feature catalog at compile time.
        "inner_edge_ids",
        "local_frame",
        "bounding_box_mm",
        "rim_curve",
        "curve_type",
        "chain_type",
        "edge_count",
        "curve_types",
        "closed",
    }
)

_COMPILER_SOURCE_FIELDS_BY_KIND: dict[str, frozenset[str]] = {
    "planar_face_datum": frozenset({"inner_edge_ids", "local_frame"}),
    "analytic_axis_datum": frozenset(
        {
            "axis_origin_mm",
            "extent_interval_mm",
            "angular_span_degrees",
            "bounding_box_mm",
        }
    ),
    "analytic_rim_datum": frozenset(
        {"rim_curve", "curve_type", "angular_span_degrees", "outward_normal"}
    ),
    "edge_chain_datum": frozenset(
        {"chain_type", "edge_count", "curve_types", "closed"}
    ),
}


class DatumArenaValidationError(ValueError):
    """Raised when source records or declarative constraints are unsafe."""


class DatumRelationKind(StrEnum):
    SAME_EQUIVALENCE = "same_equivalence"
    ANCHOR_COINCIDENT = "anchor_coincident"
    DIRECTION_PARALLEL = "direction_parallel"
    DIRECTION_PERPENDICULAR = "direction_perpendicular"
    AXIS_PARALLEL_FACE_NORMAL = "axis_parallel_face_normal"
    COAXIAL = "coaxial"
    COPLANAR = "coplanar"
    ANCHOR_MIDPOINT_AT_CENTER = "anchor_midpoint_at_center"
    MEMBER_OF = "member_of"
    ENDPOINT_OF = "endpoint_of"
    HOSTED_BY = "hosted_by"
    BOUNDARY_OF = "boundary_of"


_SYMMETRIC_RELATIONS = frozenset(
    {
        DatumRelationKind.SAME_EQUIVALENCE,
        DatumRelationKind.ANCHOR_COINCIDENT,
        DatumRelationKind.DIRECTION_PARALLEL,
        DatumRelationKind.DIRECTION_PERPENDICULAR,
        DatumRelationKind.AXIS_PARALLEL_FACE_NORMAL,
        DatumRelationKind.COAXIAL,
        DatumRelationKind.COPLANAR,
        DatumRelationKind.ANCHOR_MIDPOINT_AT_CENTER,
    }
)


SEMANTIC_RELATION_BRIDGE_CONTRACT = "datum_arena_semantic_relation_bridge_v1"

_SEMANTIC_RELATION_BRIDGE: dict[str, dict[str, Any]] = {
    "axis_perpendicular_to_face": {
        "entity_roles": ["analytic_axis_or_rim", "planar_face"],
        "required_core_facts_all": [
            DatumRelationKind.AXIS_PARALLEL_FACE_NORMAL.value
        ],
        "forbidden_interpretation": DatumRelationKind.DIRECTION_PERPENDICULAR.value,
        "sufficient_from_core": True,
        "external_proof_contract": None,
    },
    "centrally_symmetric": {
        "entity_roles": ["equivalent_source_datum", "equivalent_source_datum"],
        "required_core_facts_all": [
            DatumRelationKind.ANCHOR_MIDPOINT_AT_CENTER.value,
            DatumRelationKind.SAME_EQUIVALENCE.value,
        ],
        "forbidden_interpretation": "midpoint_fact_is_sufficient",
        "sufficient_from_core": False,
        "external_proof_contract": "full_brep_central_inversion_congruence_v1",
    },
}


class CardinalityMode(StrEnum):
    EXACT = "exact"
    ALL_EQUIVALENT = "all_equivalent"


class RankExtremum(StrEnum):
    MAXIMUM = "maximum"
    MINIMUM = "minimum"


class RelationQuantifier(StrEnum):
    ANY = "any"
    ALL = "all"


class RoleOverlapPolicy(StrEnum):
    DISJOINT = "disjoint"
    ALLOW_IDENTICAL = "allow_identical"


class GroundingStatus(StrEnum):
    UNIQUE = "unique"
    ENUMERATED = "enumerated"
    AMBIGUOUS = "ambiguous"
    NO_MATCH = "no_match"
    BLOCKED = "blocked"


class LocalDisposition(StrEnum):
    """Deterministic target-free action implied by the complete support set."""

    PENDING_CANONICAL_PLAN = "pending_canonical_plan"
    LOCAL_ACCEPT = "local_accept"
    SOURCE_COPY = "source_copy"
    HARD_ABSTAIN = "hard_abstain"


@dataclass(frozen=True)
class SourceDomainEvidence:
    """Caller-owned proof that records cover the full source B-rep domain.

    Hash values are opaque provenance anchors; this module never opens the
    referenced files.  ``compact_matches_full`` must come from an independent
    catalog comparison, not from the compact prompt itself.
    """

    source_step_sha256: str
    full_brep_sha256: str
    full_observation_sha256: str
    full_catalog_sha256: str
    compact_observation_sha256: str
    source_ledger_sha256: str
    exclusion_policy_sha256: str
    complete_full_domain: bool
    compact_matches_full: bool
    excluded_records_proven_irrelevant: bool
    target_access_count: int = 0

    def __post_init__(self) -> None:
        for label, value in (
            ("source_step_sha256", self.source_step_sha256),
            ("full_brep_sha256", self.full_brep_sha256),
            ("full_observation_sha256", self.full_observation_sha256),
            ("full_catalog_sha256", self.full_catalog_sha256),
            ("compact_observation_sha256", self.compact_observation_sha256),
            ("source_ledger_sha256", self.source_ledger_sha256),
            ("exclusion_policy_sha256", self.exclusion_policy_sha256),
        ):
            if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
                raise DatumArenaValidationError(f"{label} must be a lowercase SHA-256")
        if type(self.complete_full_domain) is not bool:
            raise DatumArenaValidationError("complete_full_domain must be a boolean")
        if type(self.compact_matches_full) is not bool:
            raise DatumArenaValidationError("compact_matches_full must be a boolean")
        if type(self.excluded_records_proven_irrelevant) is not bool:
            raise DatumArenaValidationError(
                "excluded_records_proven_irrelevant must be a boolean"
            )
        if type(self.target_access_count) is not int or self.target_access_count < 0:
            raise DatumArenaValidationError(
                "target_access_count must be a non-negative integer"
            )


@dataclass(frozen=True)
class DomainExclusion:
    record_sha256: str
    feature_id: str | None
    reason: str


@dataclass(frozen=True)
class SourceDomainCertificate:
    input_record_count: int
    canonical_datum_count: int
    canonical_feature_ids: tuple[str, ...]
    included_record_sha256s: tuple[str, ...]
    projected_record_sha256s: tuple[str, ...]
    excluded_records: tuple[DomainExclusion, ...]
    input_catalog_sha256: str
    canonical_catalog_sha256: str
    record_schema_sha256: str
    evidence: SourceDomainEvidence | None
    blockers: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.blockers


@dataclass(frozen=True)
class DatumNode:
    feature_id: str
    kind: str
    capabilities: tuple[str, ...]
    anchor_mm: tuple[float, float, float] | None
    direction: tuple[float, float, float] | None
    metrics: tuple[tuple[str, float], ...]
    equivalence_key: str | None
    source_entity_ids: tuple[str, ...]


@dataclass(frozen=True)
class DatumRelation:
    kind: DatumRelationKind
    source_id: str
    target_id: str
    witness_feature_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RankBand:
    kind: str
    metric: str
    rank: int
    feature_ids: tuple[str, ...]
    value_min: float
    value_max: float

    @property
    def cardinality(self) -> int:
        return len(self.feature_ids)


@dataclass(frozen=True)
class DatumGraph:
    contract: str
    nodes: tuple[DatumNode, ...]
    relations: tuple[DatumRelation, ...]
    rank_bands: tuple[RankBand, ...]
    domain_certificate: SourceDomainCertificate
    source_records_json: tuple[str, ...]
    scale_mm: float
    geometry_tolerance_mm: float
    topology_sha256: str
    content_sha256: str


@dataclass(frozen=True)
class AtlasSpec:
    width_px: int = 1024
    height_px: int = 1024
    max_labels: int = 48
    view_names: tuple[str, ...] = (
        "isometric",
        "front",
        "side",
        "top",
    )
    include_kinds: tuple[str, ...] = CANONICAL_GEOMETRY_DATUM_KINDS
    padding_fraction: float = 0.08

    def __post_init__(self) -> None:
        if not (256 <= self.width_px <= 4096 and 256 <= self.height_px <= 4096):
            raise DatumArenaValidationError(
                "atlas dimensions must each be between 256 and 4096 pixels"
            )
        if not (1 <= self.max_labels <= MAX_ATLAS_LABELS):
            raise DatumArenaValidationError(
                f"atlas max_labels must be between 1 and {MAX_ATLAS_LABELS}"
            )
        allowed_views = frozenset(_ATLAS_VIEWS)
        views = tuple(self.view_names)
        if not views or len(views) > len(allowed_views):
            raise DatumArenaValidationError("atlas view_names has invalid cardinality")
        if len(set(views)) != len(views) or any(
            view not in allowed_views for view in views
        ):
            raise DatumArenaValidationError("atlas view_names contains an invalid view")
        kinds = tuple(self.include_kinds)
        if len(set(kinds)) != len(kinds) or any(kind not in _KIND_ORDER for kind in kinds):
            raise DatumArenaValidationError("atlas include_kinds must be canonical")
        if not math.isfinite(self.padding_fraction) or not (
            0.0 <= self.padding_fraction <= 0.25
        ):
            raise DatumArenaValidationError(
                "atlas padding_fraction must be finite and between 0 and 0.25"
            )
        object.__setattr__(self, "view_names", views)
        object.__setattr__(self, "include_kinds", kinds)


@dataclass(frozen=True)
class AtlasLabel:
    label_id: str
    feature_id: str
    kind: str
    anchor_mm: tuple[float, float, float]
    glyph: str
    source_entity_ids: tuple[str, ...]


@dataclass(frozen=True)
class AtlasView:
    view_name: str
    camera_direction: tuple[float, float, float]
    up_direction: tuple[float, float, float]
    label_ids: tuple[str, ...]


@dataclass(frozen=True)
class VisualAtlasPacket:
    contract: str
    graph_content_sha256: str
    coordinate_frame: str
    width_px: int
    height_px: int
    padding_fraction: float
    max_labels: int
    include_kinds: tuple[str, ...]
    labels: tuple[AtlasLabel, ...]
    views: tuple[AtlasView, ...]
    omitted_feature_ids: tuple[str, ...]
    truncated: bool
    content_sha256: str


@dataclass(frozen=True)
class SelectorCardinality:
    mode: CardinalityMode = CardinalityMode.EXACT
    count: int | None = 1

    def __post_init__(self) -> None:
        mode = CardinalityMode(self.mode)
        object.__setattr__(self, "mode", mode)
        if mode is CardinalityMode.EXACT:
            if type(self.count) is not int or not (1 <= self.count <= 8):
                raise DatumArenaValidationError(
                    "exact selector count must be an integer between 1 and 8"
                )
        elif self.count is not None and (
            type(self.count) is not int or not (1 <= self.count <= 8)
        ):
            raise DatumArenaValidationError(
                "all-equivalent selector count must be null or between 1 and 8"
            )


@dataclass(frozen=True)
class RankConstraint:
    metric: str
    extremum: RankExtremum

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or _METRIC_PATTERN.fullmatch(self.metric) is None:
            raise DatumArenaValidationError("rank metric is not a bounded identifier")
        object.__setattr__(self, "extremum", RankExtremum(self.extremum))


@dataclass(frozen=True)
class DatumSelector:
    role: str
    kinds: tuple[str, ...]
    required_capabilities: tuple[str, ...] = ()
    cardinality: SelectorCardinality = field(default_factory=SelectorCardinality)
    rank: RankConstraint | None = None

    def __post_init__(self) -> None:
        _require_id(self.role, "selector role")
        kinds = tuple(sorted(set(self.kinds), key=lambda value: _KIND_ORDER.get(value, 999)))
        if not kinds or any(kind not in _KIND_ORDER for kind in kinds):
            raise DatumArenaValidationError("selector kinds must be non-empty and canonical")
        capabilities = tuple(sorted(set(self.required_capabilities)))
        if any(
            not isinstance(value, str)
            or _CAPABILITY_PATTERN.fullmatch(value) is None
            for value in capabilities
        ):
            raise DatumArenaValidationError(
                "selector capabilities must be bounded snake-case identifiers"
            )
        object.__setattr__(self, "kinds", kinds)
        object.__setattr__(self, "required_capabilities", capabilities)
        if self.rank is not None:
            if len(kinds) != 1:
                raise DatumArenaValidationError(
                    "a ranked selector must name exactly one canonical datum kind"
                )
            if self.rank.metric not in _ALLOWED_RANK_METRICS[kinds[0]]:
                raise DatumArenaValidationError(
                    f"metric {self.rank.metric!r} is not valid for {kinds[0]!r}"
                )


@dataclass(frozen=True)
class BindingRelationConstraint:
    left_role: str
    relation: DatumRelationKind
    right_role: str
    quantifier: RelationQuantifier = RelationQuantifier.ANY

    def __post_init__(self) -> None:
        _require_id(self.left_role, "left relation role")
        _require_id(self.right_role, "right relation role")
        if self.left_role == self.right_role:
            raise DatumArenaValidationError("relation roles must be distinct")
        object.__setattr__(self, "relation", DatumRelationKind(self.relation))
        object.__setattr__(self, "quantifier", RelationQuantifier(self.quantifier))


@dataclass(frozen=True)
class ParsedClauseEvidence:
    clause_id: str
    span_start: int
    span_end: int
    semantic_dimension: str
    canonical_values: tuple[str, ...]
    parser_rule: str
    value_quantifier: RelationQuantifier = RelationQuantifier.ALL

    def __post_init__(self) -> None:
        _require_id(self.clause_id, "parser clause ID")
        if (
            type(self.span_start) is not int
            or type(self.span_end) is not int
            or self.span_start < 0
            or self.span_end <= self.span_start
        ):
            raise DatumArenaValidationError("parser clause span is invalid")
        if (
            not isinstance(self.semantic_dimension, str)
            or _CAPABILITY_PATTERN.fullmatch(self.semantic_dimension) is None
        ):
            raise DatumArenaValidationError(
                "parser semantic_dimension must be a bounded snake-case identifier"
            )
        values = tuple(sorted(set(self.canonical_values)))
        if not values or any(
            not isinstance(value, str) or not value or len(value) > 128
            for value in values
        ):
            raise DatumArenaValidationError(
                "parser canonical_values must be non-empty bounded strings"
            )
        if (
            not isinstance(self.parser_rule, str)
            or _ID_PATTERN.fullmatch(self.parser_rule) is None
        ):
            raise DatumArenaValidationError("parser_rule must be a bounded identifier")
        object.__setattr__(
            self, "value_quantifier", RelationQuantifier(self.value_quantifier)
        )
        object.__setattr__(self, "canonical_values", values)


@dataclass(frozen=True)
class UnconsumedModifier:
    span_start: int
    span_end: int
    category: str

    def __post_init__(self) -> None:
        if (
            type(self.span_start) is not int
            or type(self.span_end) is not int
            or self.span_start < 0
            or self.span_end <= self.span_start
        ):
            raise DatumArenaValidationError("unconsumed modifier span is invalid")
        if (
            not isinstance(self.category, str)
            or _CAPABILITY_PATTERN.fullmatch(self.category) is None
        ):
            raise DatumArenaValidationError(
                "unconsumed modifier category must be bounded snake case"
            )


@dataclass(frozen=True)
class ComparativeMetricBinding:
    selector_role: str
    clause_id: str
    metric: str
    unit: str

    def __post_init__(self) -> None:
        _require_id(self.selector_role, "comparative selector role")
        _require_id(self.clause_id, "comparative clause ID")
        if self.metric not in _METRIC_UNITS:
            raise DatumArenaValidationError("comparative metric is unsupported")
        if self.unit != _METRIC_UNITS[self.metric]:
            raise DatumArenaValidationError(
                "comparative metric unit does not match the frozen metric map"
            )


@dataclass(frozen=True)
class DefaultProvenance:
    semantic_dimension: str
    source: str
    canonical_values: tuple[str, ...]
    evidence_sha256: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.semantic_dimension, str)
            or _CAPABILITY_PATTERN.fullmatch(self.semantic_dimension) is None
        ):
            raise DatumArenaValidationError(
                "default semantic_dimension must be bounded snake case"
            )
        if self.source not in {"source_derived", "preregistered_default"}:
            raise DatumArenaValidationError("default provenance source is unsupported")
        values = tuple(sorted(set(self.canonical_values)))
        if not values or any(
            not isinstance(value, str) or not value or len(value) > 128
            for value in values
        ):
            raise DatumArenaValidationError(
                "default canonical_values must be non-empty bounded strings"
            )
        if (
            not isinstance(self.evidence_sha256, str)
            or _SHA256_PATTERN.fullmatch(self.evidence_sha256) is None
        ):
            raise DatumArenaValidationError(
                "default evidence_sha256 must be a lowercase SHA-256"
            )
        object.__setattr__(self, "canonical_values", values)


@dataclass(frozen=True)
class ConstraintEvidence:
    """Upstream parser certificate; raw instruction text is intentionally absent."""

    request_text_sha256: str
    request_length: int
    parser_contract_sha256: str
    clauses: tuple[ParsedClauseEvidence, ...]
    unconsumed_modifiers: tuple[UnconsumedModifier, ...]
    required_dimensions: tuple[str, ...]
    completed_dimensions: tuple[str, ...]
    exact_parameter_ids: tuple[str, ...]
    parameter_union_complete: bool
    comparative_metric_bindings: tuple[ComparativeMetricBinding, ...] = ()
    default_provenance: tuple[DefaultProvenance, ...] = ()

    def __post_init__(self) -> None:
        for label, value in (
            ("request_text_sha256", self.request_text_sha256),
            ("parser_contract_sha256", self.parser_contract_sha256),
        ):
            if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
                raise DatumArenaValidationError(f"{label} must be a lowercase SHA-256")
        if type(self.request_length) is not int or self.request_length <= 0:
            raise DatumArenaValidationError("request_length must be a positive integer")
        clauses = tuple(sorted(self.clauses, key=lambda item: item.clause_id))
        if not clauses or len({item.clause_id for item in clauses}) != len(clauses):
            raise DatumArenaValidationError("parser clauses must be non-empty and unique")
        modifiers = tuple(
            sorted(
                self.unconsumed_modifiers,
                key=lambda item: (item.span_start, item.span_end, item.category),
            )
        )
        if any(
            item.span_end > self.request_length for item in (*clauses, *modifiers)
        ):
            raise DatumArenaValidationError("parser evidence span exceeds request length")
        required = tuple(sorted(set(self.required_dimensions)))
        completed = tuple(sorted(set(self.completed_dimensions)))
        for label, values in (("required", required), ("completed", completed)):
            if not values or any(
                not isinstance(value, str)
                or _CAPABILITY_PATTERN.fullmatch(value) is None
                for value in values
            ):
                raise DatumArenaValidationError(
                    f"{label} dimensions must be bounded snake-case identifiers"
                )
        parameters = tuple(sorted(set(self.exact_parameter_ids)))
        for parameter_id in parameters:
            _require_id(parameter_id, "exact parameter ID")
        if type(self.parameter_union_complete) is not bool:
            raise DatumArenaValidationError(
                "parameter_union_complete must be a boolean"
            )
        metric_bindings = tuple(
            sorted(
                self.comparative_metric_bindings,
                key=lambda item: (item.selector_role, item.clause_id, item.metric),
            )
        )
        clause_ids = {item.clause_id for item in clauses}
        if any(item.clause_id not in clause_ids for item in metric_bindings):
            raise DatumArenaValidationError(
                "comparative metric binding references an unknown parser clause"
            )
        defaults = tuple(
            sorted(self.default_provenance, key=lambda item: item.semantic_dimension)
        )
        if len({item.semantic_dimension for item in defaults}) != len(defaults):
            raise DatumArenaValidationError("default provenance dimensions must be unique")
        object.__setattr__(self, "clauses", clauses)
        object.__setattr__(self, "unconsumed_modifiers", modifiers)
        object.__setattr__(self, "required_dimensions", required)
        object.__setattr__(self, "completed_dimensions", completed)
        object.__setattr__(self, "exact_parameter_ids", parameters)
        object.__setattr__(self, "comparative_metric_bindings", metric_bindings)
        object.__setattr__(self, "default_provenance", defaults)


@dataclass(frozen=True)
class ConstraintIR:
    selectors: tuple[DatumSelector, ...]
    relations: tuple[BindingRelationConstraint, ...] = ()
    require_unique: bool = True
    max_bindings: int = 6
    overlap_policy: RoleOverlapPolicy = RoleOverlapPolicy.DISJOINT
    evidence: ConstraintEvidence | None = None
    contract: str = CONSTRAINT_IR_CONTRACT

    def __post_init__(self) -> None:
        if self.contract != CONSTRAINT_IR_CONTRACT:
            raise DatumArenaValidationError("unsupported constraint IR contract")
        selectors = tuple(sorted(self.selectors, key=lambda item: item.role))
        if not selectors or len(selectors) > MAX_SELECTOR_COUNT:
            raise DatumArenaValidationError(
                f"constraint IR must have 1 to {MAX_SELECTOR_COUNT} selectors"
            )
        roles = {selector.role for selector in selectors}
        if len(roles) != len(selectors):
            raise DatumArenaValidationError("selector roles must be unique")
        relations = tuple(
            sorted(
                self.relations,
                key=lambda item: (
                    item.left_role,
                    item.relation.value,
                    item.right_role,
                    item.quantifier.value,
                ),
            )
        )
        if len(set(relations)) != len(relations):
            raise DatumArenaValidationError("relation constraints must be unique")
        if any(
            relation.left_role not in roles or relation.right_role not in roles
            for relation in relations
        ):
            raise DatumArenaValidationError(
                "relation constraint references an unknown selector role"
            )
        if type(self.require_unique) is not bool:
            raise DatumArenaValidationError("require_unique must be a boolean")
        object.__setattr__(
            self, "overlap_policy", RoleOverlapPolicy(self.overlap_policy)
        )
        if type(self.max_bindings) is not int or not (
            1 <= self.max_bindings <= MAX_BINDINGS
        ):
            raise DatumArenaValidationError(
                f"max_bindings must be between 1 and {MAX_BINDINGS}"
            )
        if self.evidence is not None:
            clauses_by_id = {item.clause_id: item for item in self.evidence.clauses}
            binding_roles = {
                item.selector_role for item in self.evidence.comparative_metric_bindings
            }
            if not binding_roles.issubset(roles):
                raise DatumArenaValidationError(
                    "comparative metric binding references an unknown selector role"
                )
            for selector in selectors:
                matches = [
                    item
                    for item in self.evidence.comparative_metric_bindings
                    if item.selector_role == selector.role
                ]
                if selector.rank is not None and (
                    len(matches) != 1 or matches[0].metric != selector.rank.metric
                ):
                    raise DatumArenaValidationError(
                        "each ranked selector requires one exact comparative metric binding"
                    )
                if selector.rank is not None:
                    comparative_clause = clauses_by_id[matches[0].clause_id]
                    allowed_dimensions = {
                        selector.role,
                        f"binding_{selector.role}",
                    }
                    if comparative_clause.semantic_dimension not in allowed_dimensions:
                        raise DatumArenaValidationError(
                            "comparative metric clause does not bind its selector role"
                        )
        object.__setattr__(self, "selectors", selectors)
        object.__setattr__(self, "relations", relations)


@dataclass(frozen=True)
class RoleBinding:
    role: str
    feature_ids: tuple[str, ...]
    atlas_label_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateBinding:
    binding_id: str
    roles: tuple[RoleBinding, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SelectorExclusion:
    feature_id: str
    reason: str


@dataclass(frozen=True)
class SelectorAudit:
    role: str
    full_domain_count: int
    eligible_feature_ids: tuple[str, ...]
    option_count: int
    exclusions: tuple[SelectorExclusion, ...]
    rank_metric: str | None
    rank_unit: str | None
    extremum_value: float | None
    runner_up_value: float | None
    strict_margin: float | None
    tolerance: float | None
    tied_feature_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceGroundingResult:
    contract: str
    graph_content_sha256: str
    constraint_sha256: str
    status: GroundingStatus
    disposition: LocalDisposition
    selected_binding_id: str | None
    candidate_bindings: tuple[CandidateBinding, ...]
    selector_audits: tuple[SelectorAudit, ...]
    search_space_size: int
    exact_candidate_count: int | None
    candidate_domain_sha256: str | None
    support_set_sha256: str | None
    truncated: bool
    abstention_reason: str | None
    blockers: tuple[str, ...]


class CanonicalPlanStatus(StrEnum):
    READY_FOR_COMPILE = "ready_for_compile"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class SingletonSemanticDimensions:
    """Controller-owned typed dimensions used for direct canonical synthesis.

    Tuple cardinalities are preserved intentionally: construction accepts the
    complete upstream candidate sets, while synthesis blocks unless every
    required semantic dimension is a singleton.
    """

    selection_role: str
    reference_role: str
    containment_role: str | None
    cardinality_modes: tuple[SemanticCardinalityMode, ...]
    material_modes: tuple[SemanticMaterialMode, ...]
    reference_kinds: tuple[SemanticReferenceKind, ...]
    placements: tuple[SemanticReferencePlacement, ...]
    topology_classes: tuple[SemanticTopologyClass, ...]
    profile_transitions: tuple[SemanticProfileTransition, ...]
    containment_modes: tuple[SemanticContainmentMode, ...]
    primitive_families: tuple[str, ...]
    axis_polarities: tuple[str, ...]
    extent_modes: tuple[str, ...]
    parameter_ids: tuple[str, ...]
    parameter_units: tuple[tuple[str, str], ...]
    required_singleton_dimensions: tuple[str, ...] = (
        "cardinality",
        "material_mode",
        "reference_kind",
        "placement",
        "topology_class",
        "profile_transition",
        "containment_mode",
        "primitive_family",
        "axis_polarity",
        "extent_mode",
    )

    def __post_init__(self) -> None:
        _require_id(self.selection_role, "selection role")
        _require_id(self.reference_role, "reference role")
        if self.containment_role is not None:
            _require_id(self.containment_role, "containment role")
        enum_fields = (
            ("cardinality_modes", SemanticCardinalityMode, self.cardinality_modes),
            ("material_modes", SemanticMaterialMode, self.material_modes),
            ("reference_kinds", SemanticReferenceKind, self.reference_kinds),
            ("placements", SemanticReferencePlacement, self.placements),
            ("topology_classes", SemanticTopologyClass, self.topology_classes),
            (
                "profile_transitions",
                SemanticProfileTransition,
                self.profile_transitions,
            ),
            ("containment_modes", SemanticContainmentMode, self.containment_modes),
        )
        for field_name, enum_type, values in enum_fields:
            normalized = tuple(sorted({enum_type(value) for value in values}, key=lambda item: item.value))
            object.__setattr__(self, field_name, normalized)
        for field_name in ("primitive_families", "axis_polarities", "extent_modes"):
            values = tuple(sorted(set(getattr(self, field_name))))
            if any(
                not isinstance(value, str)
                or _CAPABILITY_PATTERN.fullmatch(value) is None
                for value in values
            ):
                raise DatumArenaValidationError(
                    f"{field_name} must use bounded snake-case identifiers"
                )
            object.__setattr__(self, field_name, values)
        parameters = tuple(sorted(set(self.parameter_ids)))
        for parameter_id in parameters:
            _require_id(parameter_id, "canonical parameter ID")
        units = tuple(sorted(set(self.parameter_units)))
        if any(
            parameter_id not in parameters
            or not isinstance(unit, str)
            or _CAPABILITY_PATTERN.fullmatch(unit) is None
            for parameter_id, unit in units
        ) or (
            {parameter_id for parameter_id, _ in units} != set(parameters)
            or len(units) != len(parameters)
        ):
            raise DatumArenaValidationError(
                "parameter_units must cover the exact parameter union once"
            )
        required = tuple(sorted(set(self.required_singleton_dimensions)))
        allowed = frozenset(
            {
                "cardinality",
                "material_mode",
                "reference_kind",
                "placement",
                "topology_class",
                "profile_transition",
                "containment_mode",
                "primitive_family",
                "axis_polarity",
                "extent_mode",
            }
        )
        if set(required) != allowed:
            raise DatumArenaValidationError(
                "required_singleton_dimensions must equal the frozen full set"
            )
        object.__setattr__(self, "parameter_ids", parameters)
        object.__setattr__(self, "parameter_units", units)
        object.__setattr__(self, "required_singleton_dimensions", required)


@dataclass(frozen=True)
class CriticalClauseSupport:
    clause_id: str
    semantic_dimension: str
    expected_values: tuple[str, ...]
    resolved_values: tuple[str, ...]
    value_quantifier: RelationQuantifier
    supported: bool


@dataclass(frozen=True)
class CanonicalPlanCandidate:
    contract: str
    status: CanonicalPlanStatus
    disposition: LocalDisposition
    grounding_sha256: str
    dimension_certificate_sha256: str
    plan: PlanHypothesis | None
    plan_sha256: str | None
    resolved_semantic_dimensions: tuple[tuple[str, tuple[str, ...]], ...]
    parameter_units: tuple[tuple[str, str], ...]
    default_provenance: tuple[DefaultProvenance, ...]
    critical_clause_support: tuple[CriticalClauseSupport, ...]
    all_critical_clauses_supported: bool
    support_set_sha256: str | None
    blockers: tuple[str, ...]
    content_sha256: str


_ATLAS_VIEWS: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float]]
] = {
    "isometric": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "side": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
}

_GLYPHS = {
    "planar_face_datum": "plane_patch",
    "analytic_axis_datum": "axis_line",
    "analytic_rim_datum": "rim_loop",
    "edge_chain_datum": "edge_chain",
    "closed_outer_profile_datum": "profile_loop",
    "repeated_feature_group_datum": "feature_group",
    "repeated_component_group_datum": "component_group",
    "spatial_center_datum": "center_crosshair",
    "intrinsic_extremum_datum": "extrema_pair",
}


def source_record_schema_payload() -> dict[str, Any]:
    """Return the frozen exact-key detector schema used at the graph boundary."""

    base = {
        "contract": SOURCE_RECORD_SCHEMA_CONTRACT,
        "required_fields": ["capabilities", "feature_id", "kind"],
        "allowed_fields_by_kind": {
            kind: sorted(fields)
            for kind, fields in sorted(_SOURCE_RECORD_FIELDS_BY_KIND.items())
        },
        "equivalence_fields_by_kind": {
            kind: sorted(fields)
            for kind, fields in sorted(_EQUIVALENCE_FIELDS_BY_KIND.items())
        },
        "persisted_projection_fields": sorted(_PROJECTED_SOURCE_FIELDS),
        "max_record_bytes": MAX_SOURCE_RECORD_BYTES,
    }
    return {**base, "content_sha256": sha256_json(base)}


def _validate_bounded_json(value: Any, *, depth: int = 0) -> None:
    if depth > 8:
        raise DatumArenaValidationError("source record JSON nesting exceeds the bound")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise DatumArenaValidationError("source record contains a non-finite number")
        return
    if isinstance(value, str):
        if len(value) > 4096:
            raise DatumArenaValidationError("source record string exceeds the bound")
        return
    if isinstance(value, list):
        if len(value) > 512:
            raise DatumArenaValidationError("source record array exceeds the bound")
        for item in value:
            _validate_bounded_json(item, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        if len(value) > 128 or any(
            not isinstance(key, str) or not key or len(key) > 128 for key in value
        ):
            raise DatumArenaValidationError("source record object keys are invalid")
        for item in value.values():
            _validate_bounded_json(item, depth=depth + 1)
        return
    raise DatumArenaValidationError("source record must contain only JSON values")


def _validate_equivalence_signature(
    record: Mapping[str, Any], kind: str
) -> dict[str, Any] | None:
    signature = record.get("equivalence_signature")
    if signature is None:
        return None
    if not isinstance(signature, Mapping) or not signature:
        raise DatumArenaValidationError(
            "equivalence_signature must be a non-empty object when present"
        )
    schema_kind = kind
    if kind == "repeated_feature_group_datum":
        member_kind = record.get("member_kind")
        if member_kind in _EQUIVALENCE_FIELDS_BY_KIND:
            schema_kind = str(member_kind)
    allowed = _EQUIVALENCE_FIELDS_BY_KIND[schema_kind]
    extra = sorted(set(signature) - allowed)
    if extra:
        raise DatumArenaValidationError(
            f"equivalence_signature for {kind!r} has unknown fields: {extra}"
        )
    normalized = json.loads(canonical_json(dict(signature)))
    for key, value in normalized.items():
        if key in {
            "area_mm2",
            "radius_mm",
            "diameter_mm",
            "major_radius_mm",
            "minor_radius_mm",
            "axial_length_mm",
            "length_mm",
            "perimeter_mm",
            "angular_span_degrees",
            "principal_moment",
            "principal_moment_mm5",
            "extent_mm",
            "volume_mm3",
        }:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be numeric"
                )
        elif key in {"inner_wire_count"}:
            if type(value) is not int or value < 0:
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be a non-negative integer"
                )
        elif key in {"closed", "moment_degenerate"}:
            if type(value) is not bool:
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be a boolean"
                )
        elif key in {
            "curve_type",
            "curve",
            "chain_type",
            "boundary_role",
            "member_kind",
        }:
            if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be a bounded identifier"
                )
        elif key in {"surface_types", "curve_types"} and isinstance(value, dict):
            if any(
                not isinstance(name, str)
                or _ID_PATTERN.fullmatch(name) is None
                or type(count) is not int
                or count < 0
                for name, count in value.items()
            ):
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} has an invalid histogram"
                )
        elif key in {"outer_boundary_types", "boundary_curve_types", "curve_types"}:
            if not isinstance(value, list) or any(
                not isinstance(item, str) or _ID_PATTERN.fullmatch(item) is None
                for item in value
            ):
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be an identifier array"
                )
        elif key in {
            "outer_boundary_lengths_mm",
            "edge_lengths_mm",
            "face_areas_mm2",
        }:
            if not isinstance(value, list) or any(
                isinstance(item, bool) or not isinstance(item, (int, float))
                for item in value
            ):
                raise DatumArenaValidationError(
                    f"equivalence field {key!r} must be a numeric array"
                )
    return normalized


def _validate_source_record_schema(record: Mapping[str, Any]) -> None:
    _validate_bounded_json(record)
    if len(canonical_json(dict(record)).encode("utf-8")) > MAX_SOURCE_RECORD_BYTES:
        raise DatumArenaValidationError("source record exceeds the byte bound")
    kind = record.get("kind")
    if kind not in _SOURCE_RECORD_FIELDS_BY_KIND:
        return
    missing = sorted({"feature_id", "kind", "capabilities"} - set(record))
    extra = sorted(set(record) - _SOURCE_RECORD_FIELDS_BY_KIND[str(kind)])
    if missing or extra:
        raise DatumArenaValidationError(
            f"source record schema mismatch for {kind!r}; "
            f"missing={missing}, unknown={extra}"
        )
    _validate_equivalence_signature(record, str(kind))


def _validated_id_array(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise DatumArenaValidationError(f"{label} must be an ID array")
    identifiers = [_require_id(item, label) for item in value]
    return sorted(set(identifiers))


def _validated_numeric_array(value: Any, label: str, *, length: int) -> list[float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != length
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            for item in value
        )
    ):
        raise DatumArenaValidationError(
            f"{label} must be a finite numeric array of length {length}"
        )
    return [float(item) for item in value]


def _project_compiler_source_field(key: str, value: Any) -> Any:
    """Retain only compiler-consumed subfields from an exact detector row."""

    if key in {"axis_origin_mm", "outward_normal"}:
        return _validated_numeric_array(value, key, length=3)
    if key == "extent_interval_mm":
        result = _validated_numeric_array(value, key, length=2)
        if result[1] < result[0]:
            raise DatumArenaValidationError("extent_interval_mm is reversed")
        return result
    if key == "angular_span_degrees":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0 < float(value) <= 360.00001
        ):
            raise DatumArenaValidationError("angular_span_degrees is invalid")
        return float(value)
    if key == "bounding_box_mm":
        if not isinstance(value, Mapping):
            raise DatumArenaValidationError("bounding_box_mm must be an object")
        minimum = _validated_numeric_array(
            value.get("min_mm"), "bounding_box_mm.min_mm", length=3
        )
        maximum = _validated_numeric_array(
            value.get("max_mm"), "bounding_box_mm.max_mm", length=3
        )
        if any(right < left for left, right in zip(minimum, maximum, strict=True)):
            raise DatumArenaValidationError("bounding_box_mm bounds are reversed")
        return {"min_mm": minimum, "max_mm": maximum}
    if key == "local_frame":
        if not isinstance(value, Mapping) or value.get("status") not in {
            "resolved",
            "ambiguous",
        }:
            raise DatumArenaValidationError("local_frame status is invalid")
        result: dict[str, Any] = {
            "status": str(value["status"]),
            "origin_mm": _validated_numeric_array(
                value.get("origin_mm"), "local_frame.origin_mm", length=3
            ),
        }
        if value["status"] == "resolved":
            result["x_direction"] = _validated_numeric_array(
                value.get("x_direction"), "local_frame.x_direction", length=3
            )
        return result
    if key in {"rim_curve", "curve_type", "chain_type"}:
        return _require_id(value, key)
    if key == "edge_count":
        if type(value) is not int or value <= 0:
            raise DatumArenaValidationError("edge_count must be a positive integer")
        return value
    if key == "curve_types":
        return _validated_id_array(value, key)
    if key == "closed":
        if type(value) is not bool:
            raise DatumArenaValidationError("closed must be boolean")
        return value
    raise DatumArenaValidationError("unknown compiler source projection field")


def _project_source_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Strip a validated detector row to facts consumed by this module."""

    _validate_source_record_schema(record)
    kind = str(record["kind"])
    projected: dict[str, Any] = {
        "feature_id": _require_id(record.get("feature_id"), "datum feature_id"),
        "kind": kind,
    }
    capabilities = record.get("capabilities")
    if not isinstance(capabilities, list) or any(
        not isinstance(value, str) or _CAPABILITY_PATTERN.fullmatch(value) is None
        for value in capabilities
    ):
        raise DatumArenaValidationError("datum capabilities must be an array")
    projected["capabilities"] = sorted(set(capabilities))
    signature = _validate_equivalence_signature(record, kind)
    if signature is not None:
        projected["equivalence_signature"] = signature
    scalar_or_vector_fields = (
        "center_mm",
        "origin_mm",
        "center_of_mass_mm",
        "support_endpoint_pair_mm",
        "endpoint_pair_mm",
        "axis_direction",
        "axis",
        "normal",
        "direction",
        *_METRIC_FIELDS,
    )
    for key in scalar_or_vector_fields:
        if key in record:
            projected[key] = json.loads(canonical_json(record[key]))
    for key in (
        "source_face_id",
        "face_id",
        "source_edge_id",
        "edge_id",
        "host_face_id",
        "member_kind",
    ):
        if key in record:
            projected[key] = _require_id(record[key], key)
    for key in (
        "source_face_ids",
        "source_edge_ids",
        "face_ids",
        "edge_ids",
        "host_face_ids",
        "member_feature_ids",
    ):
        if key in record:
            identifiers = _validated_id_array(record[key], key)
            if key == "member_feature_ids" and len(identifiers) != len(record[key]):
                raise DatumArenaValidationError(
                    "repeated feature group members must be unique"
                )
            projected[key] = identifiers
    for key in sorted(_COMPILER_SOURCE_FIELDS_BY_KIND.get(kind, ())):
        if key not in record:
            continue
        if key == "inner_edge_ids":
            projected[key] = _validated_id_array(record[key], key)
        else:
            projected[key] = _project_compiler_source_field(key, record[key])
    if "endpoint_interfaces" in record:
        interfaces = record["endpoint_interfaces"]
        if not isinstance(interfaces, list):
            raise DatumArenaValidationError("endpoint_interfaces must be an array")
        safe_interfaces: list[dict[str, Any]] = []
        rim_ids: set[str] = set()
        for interface in interfaces:
            if not isinstance(interface, Mapping):
                raise DatumArenaValidationError(
                    "each endpoint interface must be an object"
                )
            rim_id = _require_id(interface.get("rim_feature_id"), "rim feature ID")
            if rim_id in rim_ids:
                raise DatumArenaValidationError(
                    "endpoint interfaces must identify distinct rim features"
                )
            rim_ids.add(rim_id)
            safe_interface: dict[str, Any] = {
                "rim_feature_id": rim_id,
                "center_mm": _validated_numeric_array(
                    interface.get("center_mm"),
                    "endpoint interface center_mm",
                    length=3,
                ),
            }
            coordinate = interface.get("axial_coordinate_mm")
            if (
                isinstance(coordinate, bool)
                or not isinstance(coordinate, (int, float))
                or not math.isfinite(float(coordinate))
            ):
                raise DatumArenaValidationError(
                    "endpoint interface axial coordinate must be finite"
                )
            safe_interface["axial_coordinate_mm"] = float(coordinate)
            interval = record.get("extent_interval_mm")
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise DatumArenaValidationError(
                    "analytic axis extent interval is unavailable"
                )
            low, high = (float(value) for value in interval)
            endpoint = min(
                (low, high), key=lambda value: abs(float(coordinate) - value)
            )
            endpoint_tolerance = max(1e-6, abs(high - low) * 1e-8)
            if float(coordinate) < low - endpoint_tolerance or float(coordinate) > high + endpoint_tolerance:
                raise DatumArenaValidationError(
                    "endpoint interface coordinate lies outside the axis extent"
                )
            if abs(float(coordinate) - endpoint) > endpoint_tolerance:
                # Split/intersection rims on the cylindrical surface are not
                # semantic endpoints.  They stay in the detector census hash
                # but cannot enter ENDPOINT_OF relations or compiler placement.
                continue
            if "outward_normal" in interface:
                outward_values = _validated_numeric_array(
                    interface["outward_normal"],
                    "endpoint interface outward_normal",
                    length=3,
                )
                axis = _unit_vector(record.get("axis_direction"))
                outward = _unit_vector(outward_values)
                if (
                    axis is not None
                    and outward is not None
                ):
                    expected = tuple(
                        -value if endpoint == low else value for value in axis
                    )
                    # Detector normals are intentionally unoriented.  Only an
                    # interface that independently proves endpoint placement
                    # and the source-relative outward direction may enter the
                    # compiler projection; other rim relations remain useful
                    # but carry no placement authority.
                    if (
                        abs(float(coordinate) - endpoint) <= endpoint_tolerance
                        and _dot(outward, expected) >= 1.0 - 1e-6
                    ):
                        safe_interface["outward_normal"] = outward_values
            safe_interfaces.append(safe_interface)
        projected["endpoint_interfaces"] = sorted(
            safe_interfaces,
            key=lambda item: (
                float(item["axial_coordinate_mm"]),
                str(item["rim_feature_id"]),
            ),
        )
    if not set(projected).issubset(_PROJECTED_SOURCE_FIELDS):
        raise DatumArenaValidationError("internal source projection schema mismatch")
    return projected


def _require_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise DatumArenaValidationError(f"{label} must be a bounded identifier")
    return value


def _finite_vector(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        return None
    return result


def _unit_vector(value: Any) -> tuple[float, float, float] | None:
    vector = _finite_vector(value)
    if vector is None:
        return None
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude <= 1e-12:
        return None
    return tuple(round(component / magnitude, 12) for component in vector)


def _anchor(record: Mapping[str, Any]) -> tuple[float, float, float] | None:
    for key in ("center_mm", "origin_mm", "center_of_mass_mm"):
        vector = _finite_vector(record.get(key))
        if vector is not None:
            return tuple(round(component, 9) for component in vector)
    endpoints = record.get("support_endpoint_pair_mm", record.get("endpoint_pair_mm"))
    if isinstance(endpoints, list) and len(endpoints) == 2:
        left = _finite_vector(endpoints[0])
        right = _finite_vector(endpoints[1])
        if left is not None and right is not None:
            return tuple(round((a + b) / 2.0, 9) for a, b in zip(left, right))
    return None


def _direction(record: Mapping[str, Any]) -> tuple[float, float, float] | None:
    for key in ("axis_direction", "axis", "normal", "direction"):
        vector = _unit_vector(record.get(key))
        if vector is not None:
            return vector
    return None


def _metrics(record: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    result: list[tuple[str, float]] = []
    for key in _METRIC_FIELDS:
        if key not in record:
            continue
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DatumArenaValidationError(f"datum metric {key!r} must be numeric")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise DatumArenaValidationError(
                f"datum metric {key!r} must be finite and positive"
            )
        if key == "member_count" and (
            type(value) is not int or int(value) != number
        ):
            raise DatumArenaValidationError("member_count must be a positive integer")
        result.append((key, round(number, 9)))
    return tuple(result)


def _source_entity_ids(record: Mapping[str, Any]) -> tuple[str, ...]:
    result: set[str] = set()
    for key in ("source_face_id", "face_id", "source_edge_id", "edge_id", "host_face_id"):
        value = record.get(key)
        if isinstance(value, str) and value:
            result.add(value)
    for key in (
        "source_face_ids",
        "source_edge_ids",
        "face_ids",
        "edge_ids",
        "host_face_ids",
    ):
        values = record.get(key)
        if isinstance(values, list):
            result.update(value for value in values if isinstance(value, str) and value)
    return tuple(sorted(result))


def _node(record: Mapping[str, Any]) -> DatumNode | None:
    kind = record.get("kind")
    if kind not in _KIND_ORDER:
        return None
    feature_id = _require_id(record.get("feature_id"), "datum feature_id")
    capabilities_raw = record.get("capabilities", ())
    if not isinstance(capabilities_raw, (list, tuple)):
        raise DatumArenaValidationError(
            f"datum {feature_id!r} capabilities must be an array"
        )
    capabilities = tuple(sorted(set(capabilities_raw)))
    if any(
        not isinstance(value, str) or _CAPABILITY_PATTERN.fullmatch(value) is None
        for value in capabilities
    ):
        raise DatumArenaValidationError(
            f"datum {feature_id!r} has an invalid capability"
        )
    signature = record.get("equivalence_signature")
    equivalence_key = None
    if isinstance(signature, Mapping):
        equivalence_key = "eq_" + sha256_json(
            {"kind": kind, "signature": dict(signature)}
        )[:20]
    return DatumNode(
        feature_id=feature_id,
        kind=str(kind),
        capabilities=capabilities,
        anchor_mm=_anchor(record),
        direction=_direction(record),
        metrics=_metrics(record),
        equivalence_key=equivalence_key,
        source_entity_ids=_source_entity_ids(record),
    )


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _cross_norm(left: Sequence[float], right: Sequence[float]) -> float:
    cross = (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )
    return math.sqrt(sum(value * value for value in cross))


def _near(left: float, right: float, *, absolute: float, relative: float = 1e-8) -> bool:
    return abs(left - right) <= max(
        absolute, relative * max(abs(left), abs(right), 1.0)
    )


def _canonical_relation_endpoints(
    kind: DatumRelationKind, source_id: str, target_id: str
) -> tuple[str, str]:
    if kind in _SYMMETRIC_RELATIONS and target_id < source_id:
        return target_id, source_id
    return source_id, target_id


def _relation(
    kind: DatumRelationKind,
    source_id: str,
    target_id: str,
    witness_feature_ids: Iterable[str] = (),
) -> DatumRelation:
    source_id, target_id = _canonical_relation_endpoints(kind, source_id, target_id)
    return DatumRelation(
        kind=kind,
        source_id=source_id,
        target_id=target_id,
        witness_feature_ids=tuple(sorted(set(witness_feature_ids))),
    )


def _relation_sort_key(value: DatumRelation) -> tuple[Any, ...]:
    return (
        value.kind.value,
        value.source_id,
        value.target_id,
        value.witness_feature_ids,
    )


def _graph_scale(nodes: Sequence[DatumNode]) -> float:
    anchors = [node.anchor_mm for node in nodes if node.anchor_mm is not None]
    maximum = 0.0
    for left_index, left in enumerate(anchors):
        for right in anchors[left_index + 1 :]:
            maximum = max(maximum, _distance(left, right))
    linear_metrics = {
        "length_mm",
        "perimeter_mm",
        "radius_mm",
        "diameter_mm",
        "major_radius_mm",
        "minor_radius_mm",
        "axial_length_mm",
        "extent_mm",
    }
    maximum = max(
        maximum,
        *(
            abs(value)
            for node in nodes
            for metric, value in node.metrics
            if metric in linear_metrics
        ),
        1.0,
    )
    return round(maximum, 9)


def _metric(node: DatumNode, name: str) -> float | None:
    return dict(node.metrics).get(name)


def _rank_bands(nodes: Sequence[DatumNode]) -> tuple[RankBand, ...]:
    grouped: dict[tuple[str, str], list[tuple[float, str]]] = {}
    for node in nodes:
        for metric, value in node.metrics:
            grouped.setdefault((node.kind, metric), []).append((value, node.feature_id))
    result: list[RankBand] = []
    for (kind, metric), values in sorted(grouped.items()):
        ordered = sorted(values, key=lambda item: (-item[0], item[1]))
        bands: list[list[tuple[float, str]]] = []
        for value in ordered:
            if bands and _near(
                value[0], bands[-1][0][0], absolute=1e-9, relative=1e-8
            ):
                bands[-1].append(value)
            else:
                bands.append([value])
        for rank, band in enumerate(bands, start=1):
            result.append(
                RankBand(
                    kind=kind,
                    metric=metric,
                    rank=rank,
                    feature_ids=tuple(sorted(feature_id for _, feature_id in band)),
                    value_min=round(min(value for value, _ in band), 9),
                    value_max=round(max(value for value, _ in band), 9),
                )
            )
    return tuple(result)


def _domain_certificate_payload(value: SourceDomainCertificate) -> dict[str, Any]:
    evidence = value.evidence
    return {
        "input_record_count": value.input_record_count,
        "canonical_datum_count": value.canonical_datum_count,
        "canonical_feature_ids": list(value.canonical_feature_ids),
        "included_record_sha256s": list(value.included_record_sha256s),
        "projected_record_sha256s": list(value.projected_record_sha256s),
        "excluded_records": [
            {
                "record_sha256": item.record_sha256,
                "feature_id": item.feature_id,
                "reason": item.reason,
            }
            for item in value.excluded_records
        ],
        "input_catalog_sha256": value.input_catalog_sha256,
        "canonical_catalog_sha256": value.canonical_catalog_sha256,
        "record_schema_sha256": value.record_schema_sha256,
        "evidence": (
            {
                "source_step_sha256": evidence.source_step_sha256,
                "full_brep_sha256": evidence.full_brep_sha256,
                "full_observation_sha256": evidence.full_observation_sha256,
                "full_catalog_sha256": evidence.full_catalog_sha256,
                "compact_observation_sha256": evidence.compact_observation_sha256,
                "source_ledger_sha256": evidence.source_ledger_sha256,
                "exclusion_policy_sha256": evidence.exclusion_policy_sha256,
                "complete_full_domain": evidence.complete_full_domain,
                "compact_matches_full": evidence.compact_matches_full,
                "excluded_records_proven_irrelevant": (
                    evidence.excluded_records_proven_irrelevant
                ),
                "target_access_count": evidence.target_access_count,
            }
            if evidence is not None
            else None
        ),
        "blockers": list(value.blockers),
        "complete": value.complete,
    }


def _explicit_relations(
    raw_by_id: Mapping[str, Mapping[str, Any]],
    node_by_id: Mapping[str, DatumNode],
) -> list[DatumRelation]:
    result: list[DatumRelation] = []
    face_nodes: dict[str, list[str]] = {}
    for feature_id, record in raw_by_id.items():
        if node_by_id[feature_id].kind != "planar_face_datum":
            continue
        for key in ("source_face_id", "face_id"):
            value = record.get(key)
            if isinstance(value, str):
                face_nodes.setdefault(value, []).append(feature_id)

    for feature_id, record in raw_by_id.items():
        node = node_by_id[feature_id]
        members = record.get("member_feature_ids")
        if isinstance(members, list):
            for member_id in members:
                if member_id in node_by_id:
                    result.append(
                        _relation(
                            DatumRelationKind.MEMBER_OF,
                            str(member_id),
                            feature_id,
                        )
                    )

        interfaces = record.get("endpoint_interfaces")
        if isinstance(interfaces, list):
            for interface in interfaces:
                if not isinstance(interface, Mapping):
                    continue
                rim_id = interface.get("rim_feature_id")
                if rim_id in node_by_id:
                    result.append(
                        _relation(
                            DatumRelationKind.ENDPOINT_OF,
                            str(rim_id),
                            feature_id,
                        )
                    )

        host_face_values: set[str] = set()
        host_face = record.get("host_face_id")
        if isinstance(host_face, str):
            host_face_values.add(host_face)
        host_faces = record.get("host_face_ids")
        if isinstance(host_faces, list):
            host_face_values.update(
                value for value in host_faces if isinstance(value, str)
            )
        for entity_id in sorted(host_face_values):
            for host_id in sorted(face_nodes.get(entity_id, ())):
                if host_id == feature_id:
                    continue
                kind = (
                    DatumRelationKind.BOUNDARY_OF
                    if node.kind
                    in {
                        "analytic_rim_datum",
                        "edge_chain_datum",
                        "closed_outer_profile_datum",
                    }
                    else DatumRelationKind.HOSTED_BY
                )
                result.append(_relation(kind, feature_id, host_id))
    return result


def _validate_repeated_feature_groups(
    raw_by_id: Mapping[str, Mapping[str, Any]],
    node_by_id: Mapping[str, DatumNode],
) -> None:
    """Prove repeated-group membership from the complete projected census."""

    for group_id, record in raw_by_id.items():
        if record.get("kind") != "repeated_feature_group_datum":
            continue
        member_kind = record.get("member_kind")
        if (
            not isinstance(member_kind, str)
            or member_kind not in _KIND_ORDER
            or member_kind
            in {"repeated_feature_group_datum", "repeated_component_group_datum"}
        ):
            raise DatumArenaValidationError(
                "repeated feature group member_kind is not a canonical leaf datum kind"
            )
        member_ids = record.get("member_feature_ids")
        member_count = record.get("member_count")
        if (
            not isinstance(member_ids, list)
            or len(member_ids) < 2
            or type(member_count) is not int
            or member_count != len(member_ids)
        ):
            raise DatumArenaValidationError(
                "repeated feature group count must equal its distinct member census"
            )
        if group_id in member_ids:
            raise DatumArenaValidationError(
                "repeated feature group cannot contain itself"
            )
        group_signature = record.get("equivalence_signature")
        if not isinstance(group_signature, Mapping) or not group_signature:
            raise DatumArenaValidationError(
                "repeated feature group must bind one equivalence signature"
            )
        for member_id in member_ids:
            member = node_by_id.get(member_id)
            member_record = raw_by_id.get(member_id)
            if member is None or member_record is None:
                raise DatumArenaValidationError(
                    "repeated feature group references an unknown member"
                )
            if member.kind != member_kind:
                raise DatumArenaValidationError(
                    "repeated feature group member kind differs from member_kind"
                )
            if member_record.get("equivalence_signature") != group_signature:
                raise DatumArenaValidationError(
                    "repeated feature group members do not share its equivalence signature"
                )


def _validate_axis_endpoint_interfaces(
    raw_by_id: Mapping[str, Mapping[str, Any]],
    node_by_id: Mapping[str, DatumNode],
    *,
    tolerance_mm: float,
) -> None:
    """Cross-check compiler placement interfaces against axis and rim geometry."""

    for axis_id, record in raw_by_id.items():
        if record.get("kind") != "analytic_axis_datum":
            continue
        interfaces = record.get("endpoint_interfaces")
        if not isinstance(interfaces, list):
            raise DatumArenaValidationError(
                "analytic axis endpoint interfaces are not an array"
            )
        origin = _finite_vector(record.get("axis_origin_mm"))
        axis = _unit_vector(record.get("axis_direction"))
        interval = record.get("extent_interval_mm")
        if (
            origin is None
            or axis is None
            or not isinstance(interval, list)
            or len(interval) != 2
        ):
            raise DatumArenaValidationError(
                "analytic axis placement geometry is incomplete"
            )
        low, high = (float(value) for value in interval)
        linear_tolerance = max(float(tolerance_mm) * 10.0, 1e-6)
        for interface in interfaces:
            if not isinstance(interface, Mapping):
                raise DatumArenaValidationError(
                    "analytic axis endpoint interface is not an object"
                )
            rim_id = str(interface.get("rim_feature_id", ""))
            rim = node_by_id.get(rim_id)
            if rim is None or rim.kind != "analytic_rim_datum":
                raise DatumArenaValidationError(
                    "analytic axis endpoint references an unknown or non-rim datum"
                )
            center = _finite_vector(interface.get("center_mm"))
            coordinate_value = interface.get("axial_coordinate_mm")
            if (
                center is None
                or isinstance(coordinate_value, bool)
                or not isinstance(coordinate_value, (int, float))
                or not math.isfinite(float(coordinate_value))
            ):
                raise DatumArenaValidationError(
                    "analytic axis endpoint placement is invalid"
                )
            coordinate = float(coordinate_value)
            endpoint = min((low, high), key=lambda value: abs(coordinate - value))
            if abs(coordinate - endpoint) > linear_tolerance:
                raise DatumArenaValidationError(
                    "analytic axis interface is not located at an extent endpoint"
                )
            expected_center = tuple(
                origin[index] + axis[index] * coordinate for index in range(3)
            )
            if _distance(center, expected_center) > linear_tolerance:
                raise DatumArenaValidationError(
                    "analytic axis interface center differs from its axis endpoint"
                )
            if rim.anchor_mm is None or _distance(center, rim.anchor_mm) > linear_tolerance:
                raise DatumArenaValidationError(
                    "analytic axis interface center differs from its rim datum"
                )
            if "outward_normal" in interface:
                outward = _unit_vector(interface["outward_normal"])
                expected_outward = tuple(
                    -value if endpoint == low else value for value in axis
                )
                if (
                    abs(coordinate - endpoint) > linear_tolerance
                    or outward is None
                    or _dot(outward, expected_outward) < 1.0 - 1e-6
                ):
                    raise DatumArenaValidationError(
                        "analytic axis interface outward normal is inconsistent"
                    )


def _geometric_relations(
    nodes: Sequence[DatumNode], tolerance: float
) -> list[DatumRelation]:
    result: list[DatumRelation] = []
    center_nodes = [
        node
        for node in nodes
        if node.kind == "spatial_center_datum" and node.anchor_mm is not None
    ]
    axial_kinds = frozenset({"analytic_axis_datum", "analytic_rim_datum"})
    direction_family = {
        "planar_face_datum": "surface_normal",
        "closed_outer_profile_datum": "profile_normal",
        "analytic_axis_datum": "analytic_axis",
        "analytic_rim_datum": "analytic_axis",
        "edge_chain_datum": "linear_edge_direction",
        "intrinsic_extremum_datum": "principal_axis",
    }
    for left_index, left in enumerate(nodes):
        for right in nodes[left_index + 1 :]:
            if (
                left.equivalence_key is not None
                and left.equivalence_key == right.equivalence_key
            ):
                result.append(
                    _relation(
                        DatumRelationKind.SAME_EQUIVALENCE,
                        left.feature_id,
                        right.feature_id,
                    )
                )
            if left.anchor_mm is not None and right.anchor_mm is not None:
                delta = tuple(
                    right.anchor_mm[index] - left.anchor_mm[index]
                    for index in range(3)
                )
                if _distance(left.anchor_mm, right.anchor_mm) <= tolerance:
                    result.append(
                        _relation(
                            DatumRelationKind.ANCHOR_COINCIDENT,
                            left.feature_id,
                            right.feature_id,
                        )
                    )
                witnesses = [
                    center.feature_id
                    for center in center_nodes
                    if center.feature_id not in {left.feature_id, right.feature_id}
                    and _distance(
                        tuple(
                            (left.anchor_mm[index] + right.anchor_mm[index]) / 2.0
                            for index in range(3)
                        ),
                        center.anchor_mm,
                    )
                    <= tolerance
                ]
                if witnesses:
                    result.append(
                        _relation(
                            DatumRelationKind.ANCHOR_MIDPOINT_AT_CENTER,
                            left.feature_id,
                            right.feature_id,
                            witnesses,
                        )
                    )
            else:
                delta = None

            if left.direction is None or right.direction is None:
                continue
            absolute_dot = abs(_dot(left.direction, right.direction))
            parallel = 1.0 - absolute_dot <= 1e-7
            perpendicular = absolute_dot <= 1e-7
            compatible_directions = (
                direction_family.get(left.kind) is not None
                and direction_family.get(left.kind) == direction_family.get(right.kind)
            )
            if parallel and compatible_directions:
                result.append(
                    _relation(
                        DatumRelationKind.DIRECTION_PARALLEL,
                        left.feature_id,
                        right.feature_id,
                    )
                )
            if perpendicular and compatible_directions:
                result.append(
                    _relation(
                        DatumRelationKind.DIRECTION_PERPENDICULAR,
                        left.feature_id,
                        right.feature_id,
                    )
                )
            if parallel and (
                (left.kind in axial_kinds and right.kind == "planar_face_datum")
                or (right.kind in axial_kinds and left.kind == "planar_face_datum")
            ):
                result.append(
                    _relation(
                        DatumRelationKind.AXIS_PARALLEL_FACE_NORMAL,
                        left.feature_id,
                        right.feature_id,
                    )
                )
            if (
                parallel
                and delta is not None
                and left.kind in axial_kinds
                and right.kind in axial_kinds
                and _cross_norm(delta, left.direction) <= tolerance
            ):
                result.append(
                    _relation(
                        DatumRelationKind.COAXIAL,
                        left.feature_id,
                        right.feature_id,
                    )
                )
            if (
                parallel
                and delta is not None
                and left.kind == "planar_face_datum"
                and right.kind == "planar_face_datum"
                and abs(_dot(delta, left.direction)) <= tolerance
            ):
                result.append(
                    _relation(
                        DatumRelationKind.COPLANAR,
                        left.feature_id,
                        right.feature_id,
                    )
                )
    return result


def datum_graph_payload(graph: DatumGraph) -> dict[str, Any]:
    """Return the exact JSON-safe source graph representation."""

    return {
        "contract": graph.contract,
        "nodes": [
            {
                "feature_id": node.feature_id,
                "kind": node.kind,
                "capabilities": list(node.capabilities),
                "anchor_mm": list(node.anchor_mm) if node.anchor_mm is not None else None,
                "direction": list(node.direction) if node.direction is not None else None,
                "metrics": {key: value for key, value in node.metrics},
                "equivalence_key": node.equivalence_key,
                "source_entity_ids": list(node.source_entity_ids),
            }
            for node in graph.nodes
        ],
        "relations": [
            {
                "kind": relation.kind.value,
                "source_id": relation.source_id,
                "target_id": relation.target_id,
                "witness_feature_ids": list(relation.witness_feature_ids),
            }
            for relation in graph.relations
        ],
        "rank_bands": [
            {
                "kind": band.kind,
                "metric": band.metric,
                "rank": band.rank,
                "feature_ids": list(band.feature_ids),
                "cardinality": band.cardinality,
                "value_min": band.value_min,
                "value_max": band.value_max,
            }
            for band in graph.rank_bands
        ],
        "domain_certificate": _domain_certificate_payload(graph.domain_certificate),
        "projected_source_records_sha256": sha256_json(
            list(graph.source_records_json)
        ),
        "scale_mm": graph.scale_mm,
        "geometry_tolerance_mm": graph.geometry_tolerance_mm,
        "topology_sha256": graph.topology_sha256,
        "content_sha256": graph.content_sha256,
    }


def semantic_relation_bridge_payload() -> dict[str, Any]:
    """Return the frozen public-language to typed-fact interpretation map."""

    base = {
        "contract": SEMANTIC_RELATION_BRIDGE_CONTRACT,
        "mappings": json.loads(canonical_json(_SEMANTIC_RELATION_BRIDGE)),
    }
    return {**base, "content_sha256": sha256_json(base)}


def _topology_hash_payload(
    nodes: Sequence[DatumNode],
    relations: Sequence[DatumRelation],
    bands: Sequence[RankBand],
) -> dict[str, Any]:
    return {
        "contract": DATUM_GRAPH_CONTRACT,
        "nodes": [
            {
                "feature_id": node.feature_id,
                "kind": node.kind,
                "capabilities": list(node.capabilities),
                "metrics": {key: value for key, value in node.metrics},
                "equivalence_key": node.equivalence_key,
            }
            for node in nodes
        ],
        "relations": [
            {
                "kind": relation.kind.value,
                "source_id": relation.source_id,
                "target_id": relation.target_id,
                "witness_feature_ids": list(relation.witness_feature_ids),
            }
            for relation in relations
        ],
        "rank_bands": [
            {
                "kind": band.kind,
                "metric": band.metric,
                "rank": band.rank,
                "feature_ids": list(band.feature_ids),
                "value_min": band.value_min,
                "value_max": band.value_max,
            }
            for band in bands
        ],
    }


def _content_hash_payload(
    nodes: Sequence[DatumNode],
    relations: Sequence[DatumRelation],
    bands: Sequence[RankBand],
    *,
    scale: float,
    tolerance: float,
    topology_sha256: str,
    domain_certificate: SourceDomainCertificate,
    source_records_json: Sequence[str],
) -> dict[str, Any]:
    topology = _topology_hash_payload(nodes, relations, bands)
    return {
        **topology,
        "nodes": [
            {
                **topology["nodes"][index],
                "anchor_mm": list(node.anchor_mm) if node.anchor_mm is not None else None,
                "direction": list(node.direction) if node.direction is not None else None,
                "source_entity_ids": list(node.source_entity_ids),
            }
            for index, node in enumerate(nodes)
        ],
        "scale_mm": scale,
        "geometry_tolerance_mm": tolerance,
        "topology_sha256": topology_sha256,
        "domain_certificate": _domain_certificate_payload(domain_certificate),
        "projected_source_records_sha256": sha256_json(list(source_records_json)),
    }


def build_datum_graph(
    features: Iterable[Mapping[str, Any]],
    *,
    domain_evidence: SourceDomainEvidence | None = None,
    max_nodes: int = MAX_GRAPH_NODES,
    max_relations: int = MAX_GRAPH_RELATIONS,
) -> DatumGraph:
    """Build a bounded deterministic graph from canonical source datums."""

    if type(max_nodes) is not int or not (1 <= max_nodes <= MAX_GRAPH_NODES):
        raise DatumArenaValidationError(
            f"max_nodes must be between 1 and {MAX_GRAPH_NODES}"
        )
    if type(max_relations) is not int or not (
        1 <= max_relations <= MAX_GRAPH_RELATIONS
    ):
        raise DatumArenaValidationError(
            f"max_relations must be between 1 and {MAX_GRAPH_RELATIONS}"
        )
    input_records: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []
    projected_records: list[dict[str, Any]] = []
    nodes: list[DatumNode] = []
    exclusions: list[DomainExclusion] = []
    for raw in features:
        if not isinstance(raw, Mapping):
            raise DatumArenaValidationError("datum source records must be objects")
        record = dict(raw)
        _validate_source_record_schema(record)
        input_records.append(record)
        if record.get("kind") not in _KIND_ORDER:
            raw_feature_id = record.get("feature_id")
            exclusions.append(
                DomainExclusion(
                    record_sha256=sha256_json(record),
                    feature_id=(
                        raw_feature_id if isinstance(raw_feature_id, str) else None
                    ),
                    reason="noncanonical_datum_kind",
                )
            )
            continue
        projected = _project_source_record(record)
        node = _node(projected)
        if node is None:  # guarded by the exact canonical-kind schema above
            raise DatumArenaValidationError("canonical source projection is invalid")
        raw_records.append(record)
        projected_records.append(projected)
        nodes.append(node)
    nodes.sort(key=lambda item: (_KIND_ORDER[item.kind], item.feature_id))
    if not nodes:
        raise DatumArenaValidationError("no canonical source datums were supplied")
    if len(nodes) > max_nodes:
        raise DatumArenaValidationError(
            f"canonical source datum count exceeds the bound of {max_nodes}"
        )
    if len({node.feature_id for node in nodes}) != len(nodes):
        raise DatumArenaValidationError("canonical source datum IDs must be unique")
    raw_by_id = {
        str(record["feature_id"]): record
        for record in projected_records
        if record.get("kind") in _KIND_ORDER
    }
    node_by_id = {node.feature_id: node for node in nodes}
    _validate_repeated_feature_groups(raw_by_id, node_by_id)
    scale = _graph_scale(nodes)
    tolerance = round(max(1e-6, scale * 1e-7), 12)
    _validate_axis_endpoint_interfaces(
        raw_by_id,
        node_by_id,
        tolerance_mm=tolerance,
    )
    unmerged = [
        *_explicit_relations(raw_by_id, node_by_id),
        *_geometric_relations(nodes, tolerance),
    ]
    merged: dict[tuple[DatumRelationKind, str, str], set[str]] = {}
    for relation in unmerged:
        key = (relation.kind, relation.source_id, relation.target_id)
        merged.setdefault(key, set()).update(relation.witness_feature_ids)
    relations = tuple(
        sorted(
            (
                DatumRelation(
                    kind=kind,
                    source_id=source_id,
                    target_id=target_id,
                    witness_feature_ids=tuple(sorted(witnesses)),
                )
                for (kind, source_id, target_id), witnesses in merged.items()
            ),
            key=_relation_sort_key,
        )
    )
    if len(relations) > max_relations:
        raise DatumArenaValidationError(
            f"source datum relation count exceeds the bound of {max_relations}"
        )
    bands = _rank_bands(nodes)
    catalog_records = sorted(sha256_json(record) for record in input_records)
    canonical_records = [
        {
            "feature_id": node.feature_id,
            "kind": node.kind,
            "capabilities": list(node.capabilities),
            "anchor_mm": list(node.anchor_mm) if node.anchor_mm is not None else None,
            "direction": list(node.direction) if node.direction is not None else None,
            "metrics": {key: value for key, value in node.metrics},
            "equivalence_key": node.equivalence_key,
            "source_entity_ids": list(node.source_entity_ids),
        }
        for node in nodes
    ]
    domain_blockers: list[str] = []
    if domain_evidence is None:
        domain_blockers.append("missing_full_source_domain_evidence")
    else:
        if not domain_evidence.complete_full_domain:
            domain_blockers.append("full_source_domain_not_complete")
        if not domain_evidence.compact_matches_full:
            domain_blockers.append("compact_full_catalog_mismatch")
        if domain_evidence.target_access_count != 0:
            domain_blockers.append("nonzero_target_access_ledger")
        if domain_evidence.full_catalog_sha256 != sha256_json(catalog_records):
            domain_blockers.append("full_catalog_hash_mismatch")
        if exclusions and not domain_evidence.excluded_records_proven_irrelevant:
            domain_blockers.append("noncanonical_exclusions_not_proven_irrelevant")
    domain_certificate = SourceDomainCertificate(
        input_record_count=len(input_records),
        canonical_datum_count=len(nodes),
        canonical_feature_ids=tuple(node.feature_id for node in nodes),
        included_record_sha256s=tuple(
            sorted(sha256_json(record) for record in raw_records)
        ),
        projected_record_sha256s=tuple(
            sorted(sha256_json(record) for record in projected_records)
        ),
        excluded_records=tuple(
            sorted(
                exclusions,
                key=lambda item: (
                    item.reason,
                    item.feature_id or "",
                    item.record_sha256,
                ),
            )
        ),
        input_catalog_sha256=sha256_json(catalog_records),
        canonical_catalog_sha256=sha256_json(canonical_records),
        record_schema_sha256=source_record_schema_payload()["content_sha256"],
        evidence=domain_evidence,
        blockers=tuple(sorted(domain_blockers)),
    )
    source_records_json = tuple(
        canonical_json(raw_by_id[node.feature_id]) for node in nodes
    )
    topology_payload = _topology_hash_payload(nodes, relations, bands)
    topology_sha256 = sha256_json(topology_payload)
    content_payload = _content_hash_payload(
        nodes,
        relations,
        bands,
        scale=scale,
        tolerance=tolerance,
        topology_sha256=topology_sha256,
        domain_certificate=domain_certificate,
        source_records_json=source_records_json,
    )
    return DatumGraph(
        contract=DATUM_GRAPH_CONTRACT,
        nodes=tuple(nodes),
        relations=relations,
        rank_bands=bands,
        domain_certificate=domain_certificate,
        source_records_json=source_records_json,
        scale_mm=scale,
        geometry_tolerance_mm=tolerance,
        topology_sha256=topology_sha256,
        content_sha256=sha256_json(content_payload),
    )


def verify_datum_graph(graph: DatumGraph) -> None:
    """Recompute closed graph invariants before any downstream use."""

    if not isinstance(graph, DatumGraph) or graph.contract != DATUM_GRAPH_CONTRACT:
        raise DatumArenaValidationError("invalid source datum graph contract")
    if not graph.nodes or len(graph.nodes) > MAX_GRAPH_NODES:
        raise DatumArenaValidationError("source datum graph node count is invalid")
    expected_nodes = tuple(
        sorted(graph.nodes, key=lambda item: (_KIND_ORDER.get(item.kind, 999), item.feature_id))
    )
    if graph.nodes != expected_nodes:
        raise DatumArenaValidationError("source datum graph nodes are not canonical")
    node_ids: set[str] = set()
    for node in graph.nodes:
        _require_id(node.feature_id, "graph node feature_id")
        if node.feature_id in node_ids or node.kind not in _KIND_ORDER:
            raise DatumArenaValidationError("source datum graph node is invalid")
        node_ids.add(node.feature_id)
        if tuple(sorted(set(node.capabilities))) != node.capabilities or any(
            _CAPABILITY_PATTERN.fullmatch(value) is None for value in node.capabilities
        ):
            raise DatumArenaValidationError("graph node capabilities are invalid")
        if node.anchor_mm is not None and _finite_vector(node.anchor_mm) is None:
            raise DatumArenaValidationError("graph node anchor is invalid")
        if node.direction is not None:
            direction = _unit_vector(node.direction)
            if direction is None or any(
                abs(left - right) > 1e-10
                for left, right in zip(direction, node.direction, strict=True)
            ):
                raise DatumArenaValidationError("graph node direction is invalid")
        metric_names = [name for name, _ in node.metrics]
        if len(set(metric_names)) != len(metric_names) or any(
            name not in _METRIC_FIELDS or not math.isfinite(value)
            for name, value in node.metrics
        ):
            raise DatumArenaValidationError("graph node metrics are invalid")
        if node.equivalence_key is not None and not re.fullmatch(
            r"eq_[0-9a-f]{20}", node.equivalence_key
        ):
            raise DatumArenaValidationError("graph equivalence key is invalid")
        if tuple(sorted(set(node.source_entity_ids))) != node.source_entity_ids:
            raise DatumArenaValidationError("graph source entity IDs are invalid")
        for source_entity_id in node.source_entity_ids:
            _require_id(source_entity_id, "graph source entity ID")
    if len(graph.source_records_json) != len(graph.nodes):
        raise DatumArenaValidationError("canonical source record census is invalid")
    parsed_records: list[dict[str, Any]] = []
    rebuilt_nodes: list[DatumNode] = []
    for encoded in graph.source_records_json:
        if not isinstance(encoded, str):
            raise DatumArenaValidationError("canonical source record is not JSON text")
        try:
            record = json.loads(encoded)
        except (TypeError, json.JSONDecodeError) as error:
            raise DatumArenaValidationError("canonical source record JSON is invalid") from error
        if not isinstance(record, dict) or canonical_json(record) != encoded:
            raise DatumArenaValidationError("canonical source record is not canonical JSON")
        if _project_source_record(record) != record:
            raise DatumArenaValidationError(
                "canonical source record is not the exact safe projection"
            )
        rebuilt = _node(record)
        if rebuilt is None:
            raise DatumArenaValidationError("canonical source record is not a datum")
        parsed_records.append(record)
        rebuilt_nodes.append(rebuilt)
    if tuple(rebuilt_nodes) != graph.nodes:
        raise DatumArenaValidationError("graph nodes do not recompute from source records")
    parsed_by_id = {str(record["feature_id"]): record for record in parsed_records}
    _validate_repeated_feature_groups(
        parsed_by_id,
        {node.feature_id: node for node in rebuilt_nodes},
    )
    _validate_axis_endpoint_interfaces(
        parsed_by_id,
        {node.feature_id: node for node in rebuilt_nodes},
        tolerance_mm=graph.geometry_tolerance_mm,
    )
    if len(graph.relations) > MAX_GRAPH_RELATIONS or tuple(
        sorted(graph.relations, key=_relation_sort_key)
    ) != graph.relations:
        raise DatumArenaValidationError("source datum graph relations are not canonical")
    relation_keys: set[tuple[DatumRelationKind, str, str]] = set()
    for relation in graph.relations:
        if relation.source_id not in node_ids or relation.target_id not in node_ids:
            raise DatumArenaValidationError("graph relation references an unknown node")
        if relation.source_id == relation.target_id:
            raise DatumArenaValidationError("graph relation cannot be reflexive")
        expected_endpoints = _canonical_relation_endpoints(
            relation.kind, relation.source_id, relation.target_id
        )
        if expected_endpoints != (relation.source_id, relation.target_id):
            raise DatumArenaValidationError("symmetric graph relation is not canonical")
        key = (relation.kind, relation.source_id, relation.target_id)
        if key in relation_keys or any(
            witness not in node_ids for witness in relation.witness_feature_ids
        ):
            raise DatumArenaValidationError("graph relation evidence is invalid")
        relation_keys.add(key)
    raw_by_id = {str(record["feature_id"]): record for record in parsed_records}
    node_by_id = {node.feature_id: node for node in graph.nodes}
    derived_relations = [
        *_explicit_relations(raw_by_id, node_by_id),
        *_geometric_relations(graph.nodes, graph.geometry_tolerance_mm),
    ]
    derived_merged: dict[tuple[DatumRelationKind, str, str], set[str]] = {}
    for relation in derived_relations:
        key = (relation.kind, relation.source_id, relation.target_id)
        derived_merged.setdefault(key, set()).update(relation.witness_feature_ids)
    expected_relations = tuple(
        sorted(
            (
                DatumRelation(kind, source_id, target_id, tuple(sorted(witnesses)))
                for (kind, source_id, target_id), witnesses in derived_merged.items()
            ),
            key=_relation_sort_key,
        )
    )
    if graph.relations != expected_relations:
        raise DatumArenaValidationError("graph relations do not recompute from source records")
    if graph.rank_bands != _rank_bands(graph.nodes):
        raise DatumArenaValidationError("source datum rank bands do not recompute")
    scale = _graph_scale(graph.nodes)
    tolerance = round(max(1e-6, scale * 1e-7), 12)
    if graph.scale_mm != scale or graph.geometry_tolerance_mm != tolerance:
        raise DatumArenaValidationError("source datum graph scale is inconsistent")

    certificate = graph.domain_certificate
    if certificate.canonical_datum_count != len(graph.nodes) or (
        certificate.canonical_feature_ids != tuple(node.feature_id for node in graph.nodes)
    ):
        raise DatumArenaValidationError("source domain certificate census is invalid")
    if len(certificate.included_record_sha256s) != len(graph.nodes) or any(
        _SHA256_PATTERN.fullmatch(value) is None
        for value in certificate.included_record_sha256s
    ):
        raise DatumArenaValidationError("included source record hashes are invalid")
    expected_projected_hashes = tuple(
        sorted(sha256_json(record) for record in parsed_records)
    )
    if certificate.projected_record_sha256s != expected_projected_hashes:
        raise DatumArenaValidationError("projected source record hashes do not recompute")
    if len(certificate.projected_record_sha256s) != len(graph.nodes) or any(
        _SHA256_PATTERN.fullmatch(value) is None
        for value in certificate.projected_record_sha256s
    ):
        raise DatumArenaValidationError("projected source record hashes are invalid")
    if any(
        _SHA256_PATTERN.fullmatch(item.record_sha256) is None
        for item in certificate.excluded_records
    ):
        raise DatumArenaValidationError("excluded source record hash is invalid")
    all_record_hashes = sorted(
        [
            *certificate.included_record_sha256s,
            *(item.record_sha256 for item in certificate.excluded_records),
        ]
    )
    if certificate.input_record_count != len(all_record_hashes) or (
        certificate.input_catalog_sha256 != sha256_json(all_record_hashes)
    ):
        raise DatumArenaValidationError("source domain input catalog hash is invalid")
    canonical_records = [
        {
            "feature_id": node.feature_id,
            "kind": node.kind,
            "capabilities": list(node.capabilities),
            "anchor_mm": list(node.anchor_mm) if node.anchor_mm is not None else None,
            "direction": list(node.direction) if node.direction is not None else None,
            "metrics": {key: value for key, value in node.metrics},
            "equivalence_key": node.equivalence_key,
            "source_entity_ids": list(node.source_entity_ids),
        }
        for node in graph.nodes
    ]
    if certificate.canonical_catalog_sha256 != sha256_json(canonical_records):
        raise DatumArenaValidationError("canonical source catalog hash is invalid")
    if certificate.record_schema_sha256 != source_record_schema_payload()["content_sha256"]:
        raise DatumArenaValidationError("source record schema hash is invalid")
    expected_blockers: list[str] = []
    evidence = certificate.evidence
    if evidence is None:
        expected_blockers.append("missing_full_source_domain_evidence")
    else:
        if not evidence.complete_full_domain:
            expected_blockers.append("full_source_domain_not_complete")
        if not evidence.compact_matches_full:
            expected_blockers.append("compact_full_catalog_mismatch")
        if evidence.target_access_count != 0:
            expected_blockers.append("nonzero_target_access_ledger")
        if evidence.full_catalog_sha256 != certificate.input_catalog_sha256:
            expected_blockers.append("full_catalog_hash_mismatch")
        if (
            certificate.excluded_records
            and not evidence.excluded_records_proven_irrelevant
        ):
            expected_blockers.append("noncanonical_exclusions_not_proven_irrelevant")
    if certificate.blockers != tuple(sorted(expected_blockers)):
        raise DatumArenaValidationError("source domain certificate blockers are invalid")

    topology_payload = _topology_hash_payload(
        graph.nodes, graph.relations, graph.rank_bands
    )
    topology_sha256 = sha256_json(topology_payload)
    if graph.topology_sha256 != topology_sha256:
        raise DatumArenaValidationError("source datum topology hash is invalid")
    content_payload = _content_hash_payload(
        graph.nodes,
        graph.relations,
        graph.rank_bands,
        scale=graph.scale_mm,
        tolerance=graph.geometry_tolerance_mm,
        topology_sha256=graph.topology_sha256,
        domain_certificate=graph.domain_certificate,
        source_records_json=graph.source_records_json,
    )
    if graph.content_sha256 != sha256_json(content_payload):
        raise DatumArenaValidationError("source datum graph content hash is invalid")


def _normalized_view_vector(value: Sequence[float]) -> tuple[float, float, float]:
    magnitude = math.sqrt(sum(component * component for component in value))
    return tuple(round(component / magnitude, 9) for component in value)


def atlas_packet_payload(packet: VisualAtlasPacket) -> dict[str, Any]:
    """Return the exact JSON-safe visual-atlas render packet."""

    return {
        "contract": packet.contract,
        "graph_content_sha256": packet.graph_content_sha256,
        "coordinate_frame": packet.coordinate_frame,
        "canvas": {
            "width_px": packet.width_px,
            "height_px": packet.height_px,
            "padding_fraction": packet.padding_fraction,
            "max_labels": packet.max_labels,
        },
        "include_kinds": list(packet.include_kinds),
        "labels": [
            {
                "label_id": label.label_id,
                "feature_id": label.feature_id,
                "kind": label.kind,
                "anchor_mm": list(label.anchor_mm),
                "glyph": label.glyph,
                "source_entity_ids": list(label.source_entity_ids),
            }
            for label in packet.labels
        ],
        "views": [
            {
                "view_name": view.view_name,
                "camera_direction": list(view.camera_direction),
                "up_direction": list(view.up_direction),
                "label_ids": list(view.label_ids),
                "render_layers": ["source_solid", "datum_glyphs", "labels"],
            }
            for view in packet.views
        ],
        "omitted_feature_ids": list(packet.omitted_feature_ids),
        "truncated": packet.truncated,
        "content_sha256": packet.content_sha256,
    }


def build_visual_atlas(
    graph: DatumGraph, spec: AtlasSpec | None = None
) -> VisualAtlasPacket:
    """Create a deterministic, bounded renderer packet for source labels."""

    verify_datum_graph(graph)
    spec = spec or AtlasSpec()
    include = frozenset(spec.include_kinds)
    eligible = [
        node
        for node in graph.nodes
        if node.kind in include and node.anchor_mm is not None
    ]
    eligible.sort(key=lambda node: (_KIND_ORDER[node.kind], node.feature_id))
    selected = eligible[: spec.max_labels]
    omitted = tuple(node.feature_id for node in eligible[spec.max_labels :])
    digits = max(2, len(str(max(len(selected), 1))))
    labels = tuple(
        AtlasLabel(
            label_id=f"D{index:0{digits}d}",
            feature_id=node.feature_id,
            kind=node.kind,
            anchor_mm=node.anchor_mm,
            glyph=_GLYPHS[node.kind],
            source_entity_ids=node.source_entity_ids,
        )
        for index, node in enumerate(selected, start=1)
    )
    label_ids = tuple(label.label_id for label in labels)
    views = tuple(
        AtlasView(
            view_name=name,
            camera_direction=_normalized_view_vector(_ATLAS_VIEWS[name][0]),
            up_direction=_normalized_view_vector(_ATLAS_VIEWS[name][1]),
            label_ids=label_ids,
        )
        for name in spec.view_names
    )
    payload = {
        "contract": VISUAL_ATLAS_CONTRACT,
        "graph_content_sha256": graph.content_sha256,
        "coordinate_frame": "source_world",
        "canvas": {
            "width_px": spec.width_px,
            "height_px": spec.height_px,
            "padding_fraction": spec.padding_fraction,
            "max_labels": spec.max_labels,
        },
        "include_kinds": list(spec.include_kinds),
        "labels": [
            {
                "label_id": label.label_id,
                "feature_id": label.feature_id,
                "kind": label.kind,
                "anchor_mm": list(label.anchor_mm),
                "glyph": label.glyph,
                "source_entity_ids": list(label.source_entity_ids),
            }
            for label in labels
        ],
        "views": [
            {
                "view_name": view.view_name,
                "camera_direction": list(view.camera_direction),
                "up_direction": list(view.up_direction),
                "label_ids": list(view.label_ids),
                "render_layers": ["source_solid", "datum_glyphs", "labels"],
            }
            for view in views
        ],
        "omitted_feature_ids": list(omitted),
        "truncated": bool(omitted),
    }
    return VisualAtlasPacket(
        contract=VISUAL_ATLAS_CONTRACT,
        graph_content_sha256=graph.content_sha256,
        coordinate_frame="source_world",
        width_px=spec.width_px,
        height_px=spec.height_px,
        padding_fraction=spec.padding_fraction,
        max_labels=spec.max_labels,
        include_kinds=spec.include_kinds,
        labels=labels,
        views=views,
        omitted_feature_ids=omitted,
        truncated=bool(omitted),
        content_sha256=sha256_json(payload),
    )


def verify_visual_atlas(
    packet: VisualAtlasPacket,
    graph: DatumGraph,
    *,
    expected_spec: AtlasSpec | None = None,
) -> None:
    """Recompute atlas membership and content integrity before consumption."""

    verify_datum_graph(graph)
    if (
        not isinstance(packet, VisualAtlasPacket)
        or packet.contract != VISUAL_ATLAS_CONTRACT
        or packet.graph_content_sha256 != graph.content_sha256
    ):
        raise DatumArenaValidationError("visual atlas does not match the source graph")
    if packet.coordinate_frame != "source_world":
        raise DatumArenaValidationError("visual atlas coordinate frame is unsupported")
    if not (
        256 <= packet.width_px <= 4096
        and 256 <= packet.height_px <= 4096
        and 0.0 <= packet.padding_fraction <= 0.25
        and 1 <= packet.max_labels <= MAX_ATLAS_LABELS
    ):
        raise DatumArenaValidationError("visual atlas canvas is invalid")
    if expected_spec is not None and (
        packet.width_px != expected_spec.width_px
        or packet.height_px != expected_spec.height_px
        or packet.padding_fraction != expected_spec.padding_fraction
        or packet.max_labels != expected_spec.max_labels
        or packet.include_kinds != expected_spec.include_kinds
        or tuple(view.view_name for view in packet.views)
        != expected_spec.view_names
    ):
        raise DatumArenaValidationError(
            "visual atlas does not match the preregistered exact spec"
        )
    if not (1 <= len(packet.labels) <= MAX_ATLAS_LABELS):
        raise DatumArenaValidationError("visual atlas label count is invalid")
    node_by_id = {node.feature_id: node for node in graph.nodes}
    if (
        not packet.include_kinds
        or len(set(packet.include_kinds)) != len(packet.include_kinds)
        or any(kind not in _KIND_ORDER for kind in packet.include_kinds)
    ):
        raise DatumArenaValidationError("visual atlas include_kinds is invalid")
    eligible = sorted(
        (
            node
            for node in graph.nodes
            if node.kind in packet.include_kinds and node.anchor_mm is not None
        ),
        key=lambda node: (_KIND_ORDER[node.kind], node.feature_id),
    )
    expected_selected = eligible[: packet.max_labels]
    expected_omitted = tuple(
        node.feature_id for node in eligible[packet.max_labels :]
    )
    label_ids: set[str] = set()
    feature_ids: set[str] = set()
    for label in packet.labels:
        node = node_by_id.get(label.feature_id)
        if (
            node is None
            or node.anchor_mm is None
            or label.kind != node.kind
            or label.anchor_mm != node.anchor_mm
            or label.glyph != _GLYPHS[node.kind]
            or label.source_entity_ids != node.source_entity_ids
            or not re.fullmatch(r"D[0-9]{2,}", label.label_id)
            or label.label_id in label_ids
            or label.feature_id in feature_ids
        ):
            raise DatumArenaValidationError("visual atlas label is invalid")
        label_ids.add(label.label_id)
        feature_ids.add(label.feature_id)
    expected_digits = max(2, len(str(max(len(expected_selected), 1))))
    if tuple(label.label_id for label in packet.labels) != tuple(
        f"D{index:0{expected_digits}d}"
        for index in range(1, len(expected_selected) + 1)
    ):
        raise DatumArenaValidationError("visual atlas label IDs are not canonical")
    if tuple(label.feature_id for label in packet.labels) != tuple(
        node.feature_id for node in expected_selected
    ):
        raise DatumArenaValidationError("visual atlas label partition is not canonical")
    if len(set(packet.omitted_feature_ids)) != len(packet.omitted_feature_ids) or any(
        feature_id not in node_by_id or feature_id in feature_ids
        for feature_id in packet.omitted_feature_ids
    ):
        raise DatumArenaValidationError("visual atlas omitted-feature census is invalid")
    if packet.omitted_feature_ids != expected_omitted:
        raise DatumArenaValidationError("visual atlas omitted-feature partition is incomplete")
    if packet.truncated != bool(packet.omitted_feature_ids):
        raise DatumArenaValidationError("visual atlas truncation flag is inconsistent")
    view_names: set[str] = set()
    expected_label_ids = tuple(label.label_id for label in packet.labels)
    for view in packet.views:
        if (
            view.view_name not in _ATLAS_VIEWS
            or view.view_name in view_names
            or view.label_ids != expected_label_ids
            or view.camera_direction
            != _normalized_view_vector(_ATLAS_VIEWS[view.view_name][0])
            or view.up_direction != _normalized_view_vector(_ATLAS_VIEWS[view.view_name][1])
        ):
            raise DatumArenaValidationError("visual atlas view is invalid")
        view_names.add(view.view_name)
    if not packet.views:
        raise DatumArenaValidationError("visual atlas must contain at least one view")
    payload = atlas_packet_payload(packet)
    claimed_hash = payload.pop("content_sha256")
    if claimed_hash != sha256_json(payload):
        raise DatumArenaValidationError("visual atlas content hash is invalid")


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise DatumArenaValidationError(
            f"{label} has invalid keys "
            f"(missing={sorted(expected - set(value))}, extra={sorted(set(value) - expected)})"
        )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatumArenaValidationError(f"{label} must be an object")
    return value


def _array(value: Any, label: str, maximum: int, *, allow_empty: bool = False) -> list[Any]:
    if not isinstance(value, list):
        raise DatumArenaValidationError(f"{label} must be an array")
    if not allow_empty and not value:
        raise DatumArenaValidationError(f"{label} must not be empty")
    if len(value) > maximum:
        raise DatumArenaValidationError(f"{label} exceeds the maximum of {maximum}")
    return value


def parse_constraint_ir(payload: Mapping[str, Any]) -> ConstraintIR:
    """Parse an exact-key JSON constraint contract for source binding."""

    raw = _mapping(payload, "constraint IR")
    _exact_keys(
        raw,
        {
            "contract",
            "selectors",
            "relations",
            "require_unique",
            "max_bindings",
            "overlap_policy",
            "evidence",
        },
        "constraint IR",
    )
    selector_values = _array(
        raw["selectors"], "constraint IR selectors", MAX_SELECTOR_COUNT
    )
    selectors: list[DatumSelector] = []
    for index, value in enumerate(selector_values):
        selector = _mapping(value, f"selectors[{index}]")
        _exact_keys(
            selector,
            {"role", "kinds", "required_capabilities", "cardinality", "rank"},
            f"selectors[{index}]",
        )
        cardinality_raw = _mapping(
            selector["cardinality"], f"selectors[{index}].cardinality"
        )
        _exact_keys(
            cardinality_raw,
            {"mode", "count"},
            f"selectors[{index}].cardinality",
        )
        rank_raw = selector["rank"]
        rank: RankConstraint | None = None
        if rank_raw is not None:
            rank_mapping = _mapping(rank_raw, f"selectors[{index}].rank")
            _exact_keys(
                rank_mapping,
                {"metric", "extremum"},
                f"selectors[{index}].rank",
            )
            rank = RankConstraint(
                metric=rank_mapping["metric"],
                extremum=RankExtremum(rank_mapping["extremum"]),
            )
        selectors.append(
            DatumSelector(
                role=selector["role"],
                kinds=tuple(
                    _array(
                        selector["kinds"],
                        f"selectors[{index}].kinds",
                        len(CANONICAL_GEOMETRY_DATUM_KINDS),
                    )
                ),
                required_capabilities=tuple(
                    _array(
                        selector["required_capabilities"],
                        f"selectors[{index}].required_capabilities",
                        16,
                        allow_empty=True,
                    )
                ),
                cardinality=SelectorCardinality(
                    mode=CardinalityMode(cardinality_raw["mode"]),
                    count=cardinality_raw["count"],
                ),
                rank=rank,
            )
        )
    relation_values = _array(
        raw["relations"], "constraint IR relations", 16, allow_empty=True
    )
    relations: list[BindingRelationConstraint] = []
    for index, value in enumerate(relation_values):
        relation = _mapping(value, f"relations[{index}]")
        _exact_keys(
            relation,
            {"left_role", "relation", "right_role", "quantifier"},
            f"relations[{index}]",
        )
        relations.append(
            BindingRelationConstraint(
                left_role=relation["left_role"],
                relation=DatumRelationKind(relation["relation"]),
                right_role=relation["right_role"],
                quantifier=RelationQuantifier(relation["quantifier"]),
            )
        )
    evidence_raw = raw["evidence"]
    evidence: ConstraintEvidence | None = None
    if evidence_raw is not None:
        evidence_mapping = _mapping(evidence_raw, "constraint IR evidence")
        _exact_keys(
            evidence_mapping,
            {
                "request_text_sha256",
                "request_length",
                "parser_contract_sha256",
                "clauses",
                "unconsumed_modifiers",
                "required_dimensions",
                "completed_dimensions",
                "exact_parameter_ids",
                "parameter_union_complete",
                "comparative_metric_bindings",
                "default_provenance",
            },
            "constraint IR evidence",
        )
        clauses: list[ParsedClauseEvidence] = []
        for index, item in enumerate(
            _array(evidence_mapping["clauses"], "evidence.clauses", 64)
        ):
            clause = _mapping(item, f"evidence.clauses[{index}]")
            _exact_keys(
                clause,
                {
                    "clause_id",
                    "span_start",
                    "span_end",
                    "semantic_dimension",
                    "canonical_values",
                    "parser_rule",
                    "value_quantifier",
                },
                f"evidence.clauses[{index}]",
            )
            clauses.append(
                ParsedClauseEvidence(
                    clause_id=clause["clause_id"],
                    span_start=clause["span_start"],
                    span_end=clause["span_end"],
                    semantic_dimension=clause["semantic_dimension"],
                    canonical_values=tuple(
                        _array(
                            clause["canonical_values"],
                            f"evidence.clauses[{index}].canonical_values",
                            16,
                        )
                    ),
                    parser_rule=clause["parser_rule"],
                    value_quantifier=RelationQuantifier(clause["value_quantifier"]),
                )
            )
        modifiers: list[UnconsumedModifier] = []
        for index, item in enumerate(
            _array(
                evidence_mapping["unconsumed_modifiers"],
                "evidence.unconsumed_modifiers",
                32,
                allow_empty=True,
            )
        ):
            modifier = _mapping(item, f"evidence.unconsumed_modifiers[{index}]")
            _exact_keys(
                modifier,
                {"span_start", "span_end", "category"},
                f"evidence.unconsumed_modifiers[{index}]",
            )
            modifiers.append(
                UnconsumedModifier(
                    span_start=modifier["span_start"],
                    span_end=modifier["span_end"],
                    category=modifier["category"],
                )
            )
        comparative: list[ComparativeMetricBinding] = []
        for index, item in enumerate(
            _array(
                evidence_mapping["comparative_metric_bindings"],
                "evidence.comparative_metric_bindings",
                MAX_SELECTOR_COUNT,
                allow_empty=True,
            )
        ):
            binding = _mapping(
                item, f"evidence.comparative_metric_bindings[{index}]"
            )
            _exact_keys(
                binding,
                {"selector_role", "clause_id", "metric", "unit"},
                f"evidence.comparative_metric_bindings[{index}]",
            )
            comparative.append(
                ComparativeMetricBinding(
                    selector_role=binding["selector_role"],
                    clause_id=binding["clause_id"],
                    metric=binding["metric"],
                    unit=binding["unit"],
                )
            )
        defaults: list[DefaultProvenance] = []
        for index, item in enumerate(
            _array(
                evidence_mapping["default_provenance"],
                "evidence.default_provenance",
                32,
                allow_empty=True,
            )
        ):
            default = _mapping(item, f"evidence.default_provenance[{index}]")
            _exact_keys(
                default,
                {
                    "semantic_dimension",
                    "source",
                    "canonical_values",
                    "evidence_sha256",
                },
                f"evidence.default_provenance[{index}]",
            )
            defaults.append(
                DefaultProvenance(
                    semantic_dimension=default["semantic_dimension"],
                    source=default["source"],
                    canonical_values=tuple(
                        _array(
                            default["canonical_values"],
                            f"evidence.default_provenance[{index}].canonical_values",
                            16,
                        )
                    ),
                    evidence_sha256=default["evidence_sha256"],
                )
            )
        evidence = ConstraintEvidence(
            request_text_sha256=evidence_mapping["request_text_sha256"],
            request_length=evidence_mapping["request_length"],
            parser_contract_sha256=evidence_mapping["parser_contract_sha256"],
            clauses=tuple(clauses),
            unconsumed_modifiers=tuple(modifiers),
            required_dimensions=tuple(
                _array(
                    evidence_mapping["required_dimensions"],
                    "evidence.required_dimensions",
                    32,
                )
            ),
            completed_dimensions=tuple(
                _array(
                    evidence_mapping["completed_dimensions"],
                    "evidence.completed_dimensions",
                    32,
                )
            ),
            exact_parameter_ids=tuple(
                _array(
                    evidence_mapping["exact_parameter_ids"],
                    "evidence.exact_parameter_ids",
                    16,
                    allow_empty=True,
                )
            ),
            parameter_union_complete=evidence_mapping["parameter_union_complete"],
            comparative_metric_bindings=tuple(comparative),
            default_provenance=tuple(defaults),
        )
    return ConstraintIR(
        contract=raw["contract"],
        selectors=tuple(selectors),
        relations=tuple(relations),
        require_unique=raw["require_unique"],
        max_bindings=raw["max_bindings"],
        overlap_policy=RoleOverlapPolicy(raw["overlap_policy"]),
        evidence=evidence,
    )


def _constraint_evidence_payload(value: ConstraintEvidence) -> dict[str, Any]:
    return {
        "request_text_sha256": value.request_text_sha256,
        "request_length": value.request_length,
        "parser_contract_sha256": value.parser_contract_sha256,
        "clauses": [
            {
                "clause_id": item.clause_id,
                "span_start": item.span_start,
                "span_end": item.span_end,
                "semantic_dimension": item.semantic_dimension,
                "canonical_values": list(item.canonical_values),
                "parser_rule": item.parser_rule,
                "value_quantifier": item.value_quantifier.value,
            }
            for item in value.clauses
        ],
        "unconsumed_modifiers": [
            {
                "span_start": item.span_start,
                "span_end": item.span_end,
                "category": item.category,
            }
            for item in value.unconsumed_modifiers
        ],
        "required_dimensions": list(value.required_dimensions),
        "completed_dimensions": list(value.completed_dimensions),
        "exact_parameter_ids": list(value.exact_parameter_ids),
        "parameter_union_complete": value.parameter_union_complete,
        "comparative_metric_bindings": [
            {
                "selector_role": item.selector_role,
                "clause_id": item.clause_id,
                "metric": item.metric,
                "unit": item.unit,
            }
            for item in value.comparative_metric_bindings
        ],
        "default_provenance": [
            {
                "semantic_dimension": item.semantic_dimension,
                "source": item.source,
                "canonical_values": list(item.canonical_values),
                "evidence_sha256": item.evidence_sha256,
            }
            for item in value.default_provenance
        ],
    }


def constraint_ir_payload(value: ConstraintIR) -> dict[str, Any]:
    return {
        "contract": value.contract,
        "selectors": [
            {
                "role": selector.role,
                "kinds": list(selector.kinds),
                "required_capabilities": list(selector.required_capabilities),
                "cardinality": {
                    "mode": selector.cardinality.mode.value,
                    "count": selector.cardinality.count,
                },
                "rank": (
                    {
                        "metric": selector.rank.metric,
                        "extremum": selector.rank.extremum.value,
                    }
                    if selector.rank is not None
                    else None
                ),
            }
            for selector in value.selectors
        ],
        "relations": [
            {
                "left_role": relation.left_role,
                "relation": relation.relation.value,
                "right_role": relation.right_role,
                "quantifier": relation.quantifier.value,
            }
            for relation in value.relations
        ],
        "require_unique": value.require_unique,
        "max_bindings": value.max_bindings,
        "overlap_policy": value.overlap_policy.value,
        "evidence": (
            _constraint_evidence_payload(value.evidence)
            if value.evidence is not None
            else None
        ),
    }


def _selector_options(
    graph: DatumGraph, selector: DatumSelector
) -> tuple[tuple[tuple[str, ...], ...], SelectorAudit]:
    candidates: list[DatumNode] = []
    exclusions: list[SelectorExclusion] = []
    required_capabilities = set(selector.required_capabilities)
    for node in graph.nodes:
        if node.kind not in selector.kinds:
            exclusions.append(SelectorExclusion(node.feature_id, "kind_not_allowed"))
        elif not required_capabilities.issubset(node.capabilities):
            exclusions.append(
                SelectorExclusion(node.feature_id, "missing_required_capability")
            )
        else:
            candidates.append(node)
    extremum_value: float | None = None
    runner_up_value: float | None = None
    strict_margin: float | None = None
    rank_tolerance: float | None = None
    tied_feature_ids: tuple[str, ...] = ()
    if selector.rank is not None:
        with_metric: list[DatumNode] = []
        for node in candidates:
            if _metric(node, selector.rank.metric) is None:
                exclusions.append(
                    SelectorExclusion(node.feature_id, "missing_bound_rank_metric")
                )
            else:
                with_metric.append(node)
        candidates = with_metric
        if candidates:
            values = [
                float(_metric(node, selector.rank.metric)) for node in candidates
            ]
            best = (
                max(values)
                if selector.rank.extremum is RankExtremum.MAXIMUM
                else min(values)
            )
            rank_tolerance = max(1e-9, abs(best) * 1e-8)
            retained = [
                node
                for node in candidates
                if _near(
                    float(_metric(node, selector.rank.metric)),
                    best,
                    absolute=1e-9,
                    relative=1e-8,
                )
            ]
            retained_ids = {node.feature_id for node in retained}
            for node in candidates:
                if node.feature_id not in retained_ids:
                    exclusions.append(
                        SelectorExclusion(node.feature_id, "non_extremal_rank_band")
                    )
            non_tied_values = [
                float(_metric(node, selector.rank.metric))
                for node in candidates
                if node.feature_id not in retained_ids
            ]
            runner_up_value = (
                max(non_tied_values)
                if non_tied_values
                and selector.rank.extremum is RankExtremum.MAXIMUM
                else min(non_tied_values)
                if non_tied_values
                else None
            )
            extremum_value = round(best, 9)
            strict_margin = (
                round(abs(best - runner_up_value), 9)
                if runner_up_value is not None and len(retained) == 1
                else 0.0
                if len(retained) > 1
                else None
            )
            tied_feature_ids = tuple(sorted(node.feature_id for node in retained))
            candidates = retained
    candidates.sort(key=lambda node: node.feature_id)
    cardinality = selector.cardinality
    if cardinality.mode is CardinalityMode.EXACT:
        assert cardinality.count is not None
        option_iterator = itertools.combinations(
            (node.feature_id for node in candidates), cardinality.count
        )
    else:
        groups: dict[str, list[str]] = {}
        for node in candidates:
            if node.equivalence_key is not None:
                groups.setdefault(node.equivalence_key, []).append(node.feature_id)
        option_iterator = (
            tuple(sorted(ids))
            for _, ids in sorted(groups.items())
            if cardinality.count is None or len(ids) == cardinality.count
        )
    options: list[tuple[str, ...]] = []
    for option in option_iterator:
        options.append(tuple(option))
        if len(options) > MAX_ROLE_OPTIONS:
            raise DatumArenaValidationError(
                f"selector {selector.role!r} exceeds the bounded option space"
            )
    options_tuple = tuple(options)
    audit = SelectorAudit(
        role=selector.role,
        full_domain_count=len(graph.nodes),
        eligible_feature_ids=tuple(node.feature_id for node in candidates),
        option_count=len(options_tuple),
        exclusions=tuple(
            sorted(exclusions, key=lambda item: (item.feature_id, item.reason))
        ),
        rank_metric=selector.rank.metric if selector.rank is not None else None,
        rank_unit=(
            _METRIC_UNITS[selector.rank.metric]
            if selector.rank is not None
            else None
        ),
        extremum_value=extremum_value,
        runner_up_value=(
            round(runner_up_value, 9) if runner_up_value is not None else None
        ),
        strict_margin=strict_margin,
        tolerance=round(rank_tolerance, 12) if rank_tolerance is not None else None,
        tied_feature_ids=tied_feature_ids,
    )
    return options_tuple, audit


def _relation_exists(
    relation_index: frozenset[tuple[DatumRelationKind, str, str]],
    kind: DatumRelationKind,
    source_id: str,
    target_id: str,
) -> bool:
    source_id, target_id = _canonical_relation_endpoints(kind, source_id, target_id)
    return (kind, source_id, target_id) in relation_index


def _binding_relations_hold(
    assignments: Mapping[str, tuple[str, ...]],
    constraints: Sequence[BindingRelationConstraint],
    relation_index: frozenset[tuple[DatumRelationKind, str, str]],
) -> bool:
    for constraint in constraints:
        pairs = tuple(
            itertools.product(
                assignments[constraint.left_role], assignments[constraint.right_role]
            )
        )
        tests = tuple(
            _relation_exists(relation_index, constraint.relation, left, right)
            for left, right in pairs
        )
        if not tests:
            return False
        if constraint.quantifier is RelationQuantifier.ANY and not any(tests):
            return False
        if constraint.quantifier is RelationQuantifier.ALL and not all(tests):
            return False
    return True


def _binding_evidence(
    graph: DatumGraph,
    constraint: ConstraintIR,
    assignments: Mapping[str, tuple[str, ...]],
    audits: Mapping[str, SelectorAudit],
) -> tuple[str, ...]:
    evidence: list[str] = []
    selectors = {selector.role: selector for selector in constraint.selectors}
    for role in sorted(assignments):
        selector = selectors[role]
        evidence.append(
            f"role:{role}:cardinality:{selector.cardinality.mode.value}:"
            f"{len(assignments[role])}"
        )
        if selector.rank is not None:
            audit = audits[role]
            evidence.append(
                f"role:{role}:rank:{selector.rank.metric}:"
                f"{selector.rank.extremum.value}:unit={audit.rank_unit}:"
                f"value={audit.extremum_value}:runner_up={audit.runner_up_value}:"
                f"margin={audit.strict_margin}:tolerance={audit.tolerance}:"
                f"ties={','.join(audit.tied_feature_ids)}"
            )
    relation_map = {
        (item.kind, item.source_id, item.target_id): item
        for item in graph.relations
    }
    for item in constraint.relations:
        witnesses: list[str] = []
        for left, right in itertools.product(
            assignments[item.left_role], assignments[item.right_role]
        ):
            source, target = _canonical_relation_endpoints(item.relation, left, right)
            relation = relation_map.get((item.relation, source, target))
            if relation is not None:
                witnesses.append(
                    f"{left}>{right}"
                    + (
                        "@" + ",".join(relation.witness_feature_ids)
                        if relation.witness_feature_ids
                        else ""
                    )
                )
        evidence.append(
            f"relation:{item.left_role}:{item.relation.value}:"
            f"{item.right_role}:{item.quantifier.value}:"
            f"witnesses={';'.join(sorted(witnesses))}"
        )
    return tuple(evidence)


def grounding_result_payload(value: SourceGroundingResult) -> dict[str, Any]:
    return {
        "contract": value.contract,
        "graph_content_sha256": value.graph_content_sha256,
        "constraint_sha256": value.constraint_sha256,
        "status": value.status.value,
        "disposition": value.disposition.value,
        "selected_binding_id": value.selected_binding_id,
        "candidate_bindings": [
            {
                "binding_id": binding.binding_id,
                "roles": [
                    {
                        "role": role.role,
                        "feature_ids": list(role.feature_ids),
                        "atlas_label_ids": list(role.atlas_label_ids),
                    }
                    for role in binding.roles
                ],
                "evidence": list(binding.evidence),
            }
            for binding in value.candidate_bindings
        ],
        "selector_audits": [
            {
                "role": audit.role,
                "full_domain_count": audit.full_domain_count,
                "eligible_feature_ids": list(audit.eligible_feature_ids),
                "option_count": audit.option_count,
                "exclusions": [
                    {"feature_id": item.feature_id, "reason": item.reason}
                    for item in audit.exclusions
                ],
                "rank_metric": audit.rank_metric,
                "rank_unit": audit.rank_unit,
                "extremum_value": audit.extremum_value,
                "runner_up_value": audit.runner_up_value,
                "strict_margin": audit.strict_margin,
                "tolerance": audit.tolerance,
                "tied_feature_ids": list(audit.tied_feature_ids),
            }
            for audit in value.selector_audits
        ],
        "search_space_size": value.search_space_size,
        "exact_candidate_count": value.exact_candidate_count,
        "candidate_domain_sha256": value.candidate_domain_sha256,
        "support_set_sha256": value.support_set_sha256,
        "full_domain_exhausted": (
            value.exact_candidate_count is not None and not value.truncated
        ),
        "true_semantic_ambiguity": value.status is GroundingStatus.AMBIGUOUS,
        "truncated": value.truncated,
        "abstention_reason": value.abstention_reason,
        "blockers": list(value.blockers),
    }


def _constraint_blockers(
    constraint: ConstraintIR, audits: Sequence[SelectorAudit]
) -> tuple[str, ...]:
    blockers: list[str] = []
    evidence = constraint.evidence
    if evidence is None:
        blockers.append("missing_parser_constraint_evidence")
    else:
        if evidence.unconsumed_modifiers:
            blockers.append("unconsumed_negation_exception_or_relational_modifier")
        missing_dimensions = sorted(
            set(evidence.required_dimensions) - set(evidence.completed_dimensions)
        )
        blockers.extend(
            f"incomplete_required_dimension:{dimension}"
            for dimension in missing_dimensions
        )
        evidenced_dimensions = {
            item.semantic_dimension for item in evidence.clauses
        } | {item.semantic_dimension for item in evidence.default_provenance}
        blockers.extend(
            f"missing_clause_or_default_provenance:{dimension}"
            for dimension in sorted(
                set(evidence.required_dimensions) - evidenced_dimensions
            )
        )
        if not evidence.parameter_union_complete:
            blockers.append("incomplete_exact_parameter_union")
    if not constraint.require_unique:
        blockers.append("non_unique_grounding_policy_not_permitted")
    for audit in audits:
        if any(
            item.reason == "missing_bound_rank_metric" for item in audit.exclusions
        ):
            blockers.append(f"incomplete_rank_metric_domain:{audit.role}")
        if audit.rank_metric is not None and len(audit.tied_feature_ids) > 1:
            blockers.append(f"non_strict_superlative_tie:{audit.role}")
    return tuple(sorted(set(blockers)))


def _assignments_are_allowed(
    assignments: Mapping[str, tuple[str, ...]], policy: RoleOverlapPolicy
) -> bool:
    values = list(assignments.values())
    for left_index, left in enumerate(values):
        left_set = set(left)
        for right in values[left_index + 1 :]:
            overlap = left_set & set(right)
            if not overlap:
                continue
            if policy is RoleOverlapPolicy.DISJOINT:
                return False
            if left != right:
                return False
    return True


def ground_constraint_ir(
    graph: DatumGraph,
    constraint: ConstraintIR,
    *,
    atlas: VisualAtlasPacket | None = None,
) -> SourceGroundingResult:
    """Exhaust the bounded full domain and select only an actually unique result."""

    verify_datum_graph(graph)
    reparsed_constraint = parse_constraint_ir(constraint_ir_payload(constraint))
    if reparsed_constraint != constraint:
        raise DatumArenaValidationError("constraint IR does not round-trip canonically")
    if atlas is not None:
        verify_visual_atlas(atlas, graph)
    option_results = {
        selector.role: _selector_options(graph, selector)
        for selector in constraint.selectors
    }
    options_by_role = {
        role: value[0] for role, value in option_results.items()
    }
    audits = tuple(
        sorted((value[1] for value in option_results.values()), key=lambda item: item.role)
    )
    audit_by_role = {audit.role: audit for audit in audits}
    constraint_sha256 = sha256_json(constraint_ir_payload(constraint))
    blockers = [
        *graph.domain_certificate.blockers,
        *_constraint_blockers(constraint, audits),
    ]
    if atlas is not None:
        if atlas.truncated:
            blockers.append("truncated_visual_atlas")
        label_ids = {label.feature_id for label in atlas.labels}
        unrenderable = sorted(
            {
                feature_id
                for options in options_by_role.values()
                for option in options
                for feature_id in option
                if feature_id not in label_ids
            }
        )
        blockers.extend(
            f"unrenderable_selector_feature:{feature_id}"
            for feature_id in unrenderable
        )
    roles = tuple(sorted(options_by_role))
    search_space = math.prod(len(options_by_role[role]) for role in roles)
    if search_space > MAX_FULL_BINDING_SEARCH_SPACE:
        blockers.append("full_binding_search_space_exceeds_frozen_bound")
    if blockers:
        return SourceGroundingResult(
            contract=GROUNDING_CONTRACT,
            graph_content_sha256=graph.content_sha256,
            constraint_sha256=constraint_sha256,
            status=GroundingStatus.BLOCKED,
            disposition=LocalDisposition.HARD_ABSTAIN,
            selected_binding_id=None,
            candidate_bindings=(),
            selector_audits=audits,
            search_space_size=search_space,
            exact_candidate_count=None,
            candidate_domain_sha256=None,
            support_set_sha256=None,
            truncated=False,
            abstention_reason="incomplete_or_unsafe_source_certificate",
            blockers=tuple(sorted(set(blockers))),
        )
    if any(not options for options in options_by_role.values()):
        empty_support_sha256 = sha256_json(
            {
                "graph_content_sha256": graph.content_sha256,
                "constraint_sha256": constraint_sha256,
                "assignments": [],
            }
        )
        return SourceGroundingResult(
            contract=GROUNDING_CONTRACT,
            graph_content_sha256=graph.content_sha256,
            constraint_sha256=constraint_sha256,
            status=GroundingStatus.NO_MATCH,
            disposition=LocalDisposition.SOURCE_COPY,
            selected_binding_id=None,
            candidate_bindings=(),
            selector_audits=audits,
            search_space_size=0,
            exact_candidate_count=0,
            candidate_domain_sha256=empty_support_sha256,
            support_set_sha256=empty_support_sha256,
            truncated=False,
            abstention_reason="no_source_binding",
            blockers=(),
        )
    relation_index = frozenset(
        (relation.kind, relation.source_id, relation.target_id)
        for relation in graph.relations
    )
    assignment_payloads: list[dict[str, list[str]]] = []
    for option_product in itertools.product(
        *(options_by_role[role] for role in roles)
    ):
        assignments = dict(zip(roles, option_product, strict=True))
        if not _assignments_are_allowed(assignments, constraint.overlap_policy):
            continue
        if not _binding_relations_hold(
            assignments, constraint.relations, relation_index
        ):
            continue
        assignment_payloads.append({
            role: list(assignments[role]) for role in sorted(assignments)
        })
    assignment_payloads.sort(key=sha256_json)
    candidate_domain_sha256 = sha256_json(
        {
            "graph_content_sha256": graph.content_sha256,
            "constraint_sha256": constraint_sha256,
            "assignments": assignment_payloads,
        }
    )
    exact_count = len(assignment_payloads)
    if exact_count > constraint.max_bindings:
        return SourceGroundingResult(
            contract=GROUNDING_CONTRACT,
            graph_content_sha256=graph.content_sha256,
            constraint_sha256=constraint_sha256,
            status=GroundingStatus.AMBIGUOUS,
            disposition=LocalDisposition.SOURCE_COPY,
            selected_binding_id=None,
            candidate_bindings=(),
            selector_audits=audits,
            search_space_size=search_space,
            exact_candidate_count=exact_count,
            candidate_domain_sha256=candidate_domain_sha256,
            support_set_sha256=candidate_domain_sha256,
            truncated=False,
            abstention_reason="ambiguous_source_binding_not_materialized",
            blockers=(),
        )
    label_by_feature = (
        {label.feature_id: label.label_id for label in atlas.labels}
        if atlas is not None
        else {}
    )
    found: list[CandidateBinding] = []
    for assignment_payload in assignment_payloads:
        assignments = {
            role: tuple(feature_ids)
            for role, feature_ids in assignment_payload.items()
        }
        binding_identity = {
            "graph_content_sha256": graph.content_sha256,
            "constraint_sha256": constraint_sha256,
            "assignments": assignment_payload,
        }
        binding_id = "binding_" + sha256_json(binding_identity)[:20]
        found.append(
            CandidateBinding(
                binding_id=binding_id,
                roles=tuple(
                    RoleBinding(
                        role=role,
                        feature_ids=assignments[role],
                        atlas_label_ids=tuple(
                            label_by_feature[feature_id]
                            for feature_id in assignments[role]
                            if feature_id in label_by_feature
                        ),
                    )
                    for role in roles
                ),
                evidence=_binding_evidence(
                    graph, constraint, assignments, audit_by_role
                ),
            )
        )
    found.sort(key=lambda binding: binding.binding_id)
    if not found:
        status = GroundingStatus.NO_MATCH
        disposition = LocalDisposition.SOURCE_COPY
        selected = None
        abstention = "no_source_binding"
    elif len(found) == 1:
        status = GroundingStatus.UNIQUE
        disposition = LocalDisposition.PENDING_CANONICAL_PLAN
        selected = found[0].binding_id
        abstention = None
    elif constraint.require_unique:
        status = GroundingStatus.AMBIGUOUS
        disposition = LocalDisposition.SOURCE_COPY
        selected = None
        abstention = "ambiguous_source_binding"
    else:
        status = GroundingStatus.ENUMERATED
        disposition = LocalDisposition.HARD_ABSTAIN
        selected = None
        abstention = None
    return SourceGroundingResult(
        contract=GROUNDING_CONTRACT,
        graph_content_sha256=graph.content_sha256,
        constraint_sha256=constraint_sha256,
        status=status,
        disposition=disposition,
        selected_binding_id=selected,
        candidate_bindings=tuple(found),
        selector_audits=audits,
        search_space_size=search_space,
        exact_candidate_count=exact_count,
        candidate_domain_sha256=candidate_domain_sha256,
        support_set_sha256=candidate_domain_sha256,
        truncated=False,
        abstention_reason=abstention,
        blockers=(),
    )


def verify_grounding_result(
    value: SourceGroundingResult,
    graph: DatumGraph,
    constraint: ConstraintIR,
    *,
    atlas: VisualAtlasPacket | None = None,
) -> None:
    """Recompute the full grounding certificate; declarations are not trusted."""

    recomputed = ground_constraint_ir(graph, constraint, atlas=atlas)
    if value != recomputed:
        raise DatumArenaValidationError("source grounding result does not recompute")


def _semantic_dimensions_payload(value: SingletonSemanticDimensions) -> dict[str, Any]:
    return {
        "selection_role": value.selection_role,
        "reference_role": value.reference_role,
        "containment_role": value.containment_role,
        "cardinality_modes": [item.value for item in value.cardinality_modes],
        "material_modes": [item.value for item in value.material_modes],
        "reference_kinds": [item.value for item in value.reference_kinds],
        "placements": [item.value for item in value.placements],
        "topology_classes": [item.value for item in value.topology_classes],
        "profile_transitions": [item.value for item in value.profile_transitions],
        "containment_modes": [item.value for item in value.containment_modes],
        "primitive_families": list(value.primitive_families),
        "axis_polarities": list(value.axis_polarities),
        "extent_modes": list(value.extent_modes),
        "parameter_ids": list(value.parameter_ids),
        "parameter_units": [
            {"parameter_id": parameter_id, "unit": unit}
            for parameter_id, unit in value.parameter_units
        ],
        "required_singleton_dimensions": list(value.required_singleton_dimensions),
    }


def _singleton_dimension_values(
    value: SingletonSemanticDimensions,
) -> dict[str, tuple[str, ...]]:
    return {
        "cardinality": tuple(item.value for item in value.cardinality_modes),
        "material_mode": tuple(item.value for item in value.material_modes),
        "reference_kind": tuple(item.value for item in value.reference_kinds),
        "placement": tuple(item.value for item in value.placements),
        "topology_class": tuple(item.value for item in value.topology_classes),
        "profile_transition": tuple(
            item.value for item in value.profile_transitions
        ),
        "containment_mode": tuple(item.value for item in value.containment_modes),
        "primitive_family": value.primitive_families,
        "axis_polarity": value.axis_polarities,
        "extent_mode": value.extent_modes,
    }


def _clause_support(
    evidence: ConstraintEvidence,
    resolved: Mapping[str, tuple[str, ...]],
) -> tuple[CriticalClauseSupport, ...]:
    aliases = {
        "scope": "selection",
        "selection": "selection",
        "reference": "reference",
        "cardinality": "cardinality",
        "material_mode": "material_mode",
        "reference_kind": "reference_kind",
        "placement": "placement",
        "topology_class": "topology_class",
        "profile_transition": "profile_transition",
        "containment_mode": "containment_mode",
        "containment_reference": "containment_reference",
        "primitive_family": "primitive_family",
        "axis_polarity": "axis_polarity",
        "extent_mode": "extent_mode",
        "parameter_binding": "parameter_binding",
        "units": "units",
    }
    result: list[CriticalClauseSupport] = []
    for clause in evidence.clauses:
        resolved_key = aliases.get(clause.semantic_dimension)
        if (
            resolved_key is None
            and clause.semantic_dimension.startswith(("binding_", "relation_"))
        ):
            resolved_key = clause.semantic_dimension
        values = resolved.get(resolved_key, ()) if resolved_key is not None else ()
        result.append(
            CriticalClauseSupport(
                clause_id=clause.clause_id,
                semantic_dimension=clause.semantic_dimension,
                expected_values=clause.canonical_values,
                resolved_values=values,
                value_quantifier=clause.value_quantifier,
                supported=bool(values)
                and (
                    set(clause.canonical_values) == set(values)
                    if clause.value_quantifier is RelationQuantifier.ALL
                    else bool(set(clause.canonical_values) & set(values))
                ),
            )
        )
    return tuple(result)


def canonical_plan_candidate_payload(value: CanonicalPlanCandidate) -> dict[str, Any]:
    return {
        "contract": value.contract,
        "status": value.status.value,
        "disposition": value.disposition.value,
        "grounding_sha256": value.grounding_sha256,
        "dimension_certificate_sha256": value.dimension_certificate_sha256,
        "plan": plan_payload(value.plan) if value.plan is not None else None,
        "plan_sha256": value.plan_sha256,
        "resolved_semantic_dimensions": {
            key: list(values) for key, values in value.resolved_semantic_dimensions
        },
        "parameter_units": [
            {"parameter_id": parameter_id, "unit": unit}
            for parameter_id, unit in value.parameter_units
        ],
        "default_provenance": [
            {
                "semantic_dimension": item.semantic_dimension,
                "source": item.source,
                "canonical_values": list(item.canonical_values),
                "evidence_sha256": item.evidence_sha256,
            }
            for item in value.default_provenance
        ],
        "critical_clause_support": [
            {
                "clause_id": item.clause_id,
                "semantic_dimension": item.semantic_dimension,
                "expected_values": list(item.expected_values),
                "resolved_values": list(item.resolved_values),
                "value_quantifier": item.value_quantifier.value,
                "supported": item.supported,
            }
            for item in value.critical_clause_support
        ],
        "critical_clause_ids": [
            item.clause_id for item in value.critical_clause_support
        ],
        "all_critical_clauses_supported": value.all_critical_clauses_supported,
        "support_set_sha256": value.support_set_sha256,
        "blockers": list(value.blockers),
        "content_sha256": value.content_sha256,
    }


def _canonical_plan_provenance_blockers(
    evidence: ConstraintEvidence,
    resolved: Mapping[str, tuple[str, ...]],
    *,
    required_role_dimensions: Sequence[str] = (),
) -> tuple[str, ...]:
    required = frozenset(
        {
            "selection",
            "reference",
            "cardinality",
            "material_mode",
            "reference_kind",
            "placement",
            "topology_class",
            "profile_transition",
            "containment_mode",
            "primitive_family",
            "axis_polarity",
            "extent_mode",
            "parameter_binding",
            "units",
        }
        | set(required_role_dimensions)
    )
    blockers: list[str] = []
    declared = set(evidence.required_dimensions)
    completed = set(evidence.completed_dimensions)
    for dimension in sorted(required - declared):
        blockers.append(f"canonical_dimension_not_required_by_parser:{dimension}")
    for dimension in sorted(required - completed):
        blockers.append(f"canonical_dimension_not_completed_by_parser:{dimension}")
    clauses_by_dimension: dict[str, list[ParsedClauseEvidence]] = {}
    for clause in evidence.clauses:
        clauses_by_dimension.setdefault(clause.semantic_dimension, []).append(clause)
    defaults_by_dimension = {
        item.semantic_dimension: item for item in evidence.default_provenance
    }
    for default in evidence.default_provenance:
        allowed = _ALLOWED_OPEN_DEFAULTS.get(default.semantic_dimension, frozenset())
        if default.canonical_values not in allowed:
            blockers.append(
                f"default_not_in_frozen_open_allowlist:{default.semantic_dimension}"
            )
    for dimension in sorted(required):
        clauses = clauses_by_dimension.get(dimension, [])
        default = defaults_by_dimension.get(dimension)
        if len(clauses) + int(default is not None) != 1:
            blockers.append(f"non_exact_provenance_cardinality:{dimension}")
            continue
        actual = resolved.get(dimension, ())
        normalized_actual = actual or ("none",)
        if clauses:
            clause = clauses[0]
            if clause.value_quantifier is not RelationQuantifier.ALL or (
                set(clause.canonical_values) != set(normalized_actual)
            ):
                blockers.append(f"clause_does_not_exactly_resolve:{dimension}")
        elif default is not None and default.canonical_values != tuple(
            sorted(normalized_actual)
        ):
            blockers.append(f"default_does_not_exactly_resolve:{dimension}")
    return tuple(sorted(set(blockers)))


def build_canonical_plan_candidate(
    graph: DatumGraph,
    constraint: ConstraintIR,
    grounding: SourceGroundingResult,
    dimensions: SingletonSemanticDimensions,
    *,
    atlas: VisualAtlasPacket | None = None,
) -> CanonicalPlanCandidate:
    """Synthesize one typed plan only from complete controller-owned singletons."""

    verify_grounding_result(grounding, graph, constraint, atlas=atlas)
    grounding_sha256 = sha256_json(grounding_result_payload(grounding))
    dimension_payload = _semantic_dimensions_payload(dimensions)
    dimension_sha256 = sha256_json(dimension_payload)
    blockers: list[str] = []
    dimension_values = _singleton_dimension_values(dimensions)
    for dimension in dimensions.required_singleton_dimensions:
        if len(dimension_values[dimension]) != 1:
            blockers.append(f"non_singleton_semantic_dimension:{dimension}")
    if grounding.status is not GroundingStatus.UNIQUE or (
        grounding.exact_candidate_count != 1
    ):
        blockers.append("source_binding_is_not_full_domain_unique")
    binding = (
        grounding.candidate_bindings[0]
        if len(grounding.candidate_bindings) == 1
        else None
    )
    roles = {role.role: role.feature_ids for role in binding.roles} if binding else {}
    for role in (dimensions.selection_role, dimensions.reference_role):
        if role not in roles:
            blockers.append(f"missing_grounded_role:{role}")
    if dimensions.containment_role is not None and dimensions.containment_role not in roles:
        blockers.append(f"missing_grounded_role:{dimensions.containment_role}")
    selector_by_role = {selector.role: selector for selector in constraint.selectors}
    selection_selector = selector_by_role.get(dimensions.selection_role)
    if binding is not None and selection_selector is not None and len(dimensions.cardinality_modes) == 1:
        selection_ids = roles.get(dimensions.selection_role, ())
        semantic_cardinality = dimensions.cardinality_modes[0]
        if selection_selector.cardinality.mode is CardinalityMode.EXACT:
            if semantic_cardinality is not SemanticCardinalityMode.EXACT_SELECTED:
                blockers.append("semantic_cardinality_does_not_match_exact_selector")
            if len(selection_ids) != selection_selector.cardinality.count:
                blockers.append("exact_selector_binding_count_mismatch")
        else:
            if semantic_cardinality is not SemanticCardinalityMode.ALL_EQUIVALENT:
                blockers.append(
                    "semantic_cardinality_does_not_match_equivalence_selector"
                )
            node_by_id = {node.feature_id: node for node in graph.nodes}
            keys = {
                node_by_id[feature_id].equivalence_key
                for feature_id in selection_ids
                if feature_id in node_by_id
            }
            if len(keys) != 1 or None in keys:
                blockers.append("equivalence_selector_binding_has_no_unique_class")
            else:
                key = next(iter(keys))
                closure = tuple(
                    sorted(
                        node.feature_id
                        for node in graph.nodes
                        if node.equivalence_key == key
                        and node.kind in selection_selector.kinds
                        and set(selection_selector.required_capabilities).issubset(
                            node.capabilities
                        )
                    )
                )
                if tuple(sorted(selection_ids)) != closure:
                    blockers.append("equivalence_selector_binding_is_not_full_closure")
    if binding is not None and len(dimensions.reference_kinds) == 1:
        selection_ids = tuple(roles.get(dimensions.selection_role, ()))
        reference_ids = tuple(roles.get(dimensions.reference_role, ()))
        reference_kind = dimensions.reference_kinds[0]
        if reference_kind is SemanticReferenceKind.SELECTED_FEATURE and (
            reference_ids != selection_ids
        ):
            blockers.append("selected_feature_reference_does_not_equal_selection")
        elif reference_kind is SemanticReferenceKind.SOURCE_DATUM:
            graph_ids = {node.feature_id for node in graph.nodes}
            if not reference_ids or not set(reference_ids).issubset(graph_ids):
                blockers.append("source_datum_reference_is_not_graph_grounded")
    evidence = constraint.evidence
    if evidence is None:
        blockers.append("missing_parser_constraint_evidence")
    elif tuple(evidence.exact_parameter_ids) != dimensions.parameter_ids:
        blockers.append("canonical_plan_parameter_union_mismatch")
    if len(dimensions.placements) == 1 and len(dimensions.extent_modes) == 1 and (
        dimensions.extent_modes[0] != dimensions.placements[0].value
    ):
        blockers.append("extent_mode_does_not_match_typed_placement")
    if len(dimensions.topology_classes) == 1 and len(dimensions.primitive_families) == 1:
        allowed_primitives = {
            SemanticTopologyClass.EDGE_TRANSITION: {"edge_transition"},
            SemanticTopologyClass.PROFILE_SWEEP: {"profile_sweep"},
            SemanticTopologyClass.AXISYMMETRIC_PROFILE: {
                "axisymmetric_cylinder",
                "axisymmetric_profile",
            },
            SemanticTopologyClass.FEATURE_COPY: {"feature_copy"},
            SemanticTopologyClass.TEXT_RELIEF: {"text_relief"},
        }[dimensions.topology_classes[0]]
        if dimensions.primitive_families[0] not in allowed_primitives:
            blockers.append("primitive_family_does_not_match_topology")
    if len(dimensions.placements) == 1 and len(dimensions.axis_polarities) == 1:
        placement = dimensions.placements[0]
        polarity = dimensions.axis_polarities[0]
        if placement is SemanticReferencePlacement.OUTWARD_FROM_DATUM and polarity != "source_outward":
            blockers.append("axis_polarity_does_not_match_outward_placement")
        elif placement is SemanticReferencePlacement.INTO_HOST and polarity != "source_inward":
            blockers.append("axis_polarity_does_not_match_inward_placement")
        elif placement not in {
            SemanticReferencePlacement.OUTWARD_FROM_DATUM,
            SemanticReferencePlacement.INTO_HOST,
        } and polarity not in {"unoriented", "not_applicable"}:
            blockers.append("axis_polarity_is_not_source_relative")

    resolved: dict[str, tuple[str, ...]] = dict(dimension_values)
    for role, feature_ids in sorted(roles.items()):
        resolved[f"binding_{role}"] = tuple(feature_ids)
    resolved["selection"] = tuple(roles.get(dimensions.selection_role, ()))
    resolved["reference"] = tuple(roles.get(dimensions.reference_role, ()))
    resolved["parameter_binding"] = dimensions.parameter_ids
    resolved["units"] = tuple(
        f"{parameter_id}:{unit}" for parameter_id, unit in dimensions.parameter_units
    )
    containment_ids_for_certificate: tuple[str, ...] = ()
    if len(dimensions.containment_modes) == 1 and binding is not None:
        if dimensions.containment_role is not None:
            containment_ids_for_certificate = tuple(
                roles.get(dimensions.containment_role, ())
            )
        elif dimensions.containment_modes[0] is SemanticContainmentMode.HOST_BBOX:
            containment_ids_for_certificate = ("host_bbox",)
        else:
            containment_ids_for_certificate = tuple(
                roles.get(dimensions.selection_role, ())
            )
    resolved["containment_reference"] = containment_ids_for_certificate
    relation_dimensions: list[str] = []
    for index, relation in enumerate(constraint.relations, start=1):
        dimension = f"relation_{index:03d}"
        relation_dimensions.append(dimension)
        resolved[dimension] = (
            f"{relation.left_role}:{relation.relation.value}:"
            f"{relation.right_role}:{relation.quantifier.value}",
        )
    if evidence is not None:
        required_role_dimensions = []
        for role in sorted(roles):
            if role == dimensions.selection_role:
                dimension = "selection"
            elif role == dimensions.reference_role:
                dimension = "reference"
            elif role == dimensions.containment_role:
                dimension = "containment_reference"
            else:
                dimension = f"binding_{role}"
            required_role_dimensions.append(dimension)
        required_role_dimensions.extend(relation_dimensions)
        blockers.extend(
            _canonical_plan_provenance_blockers(
                evidence,
                resolved,
                required_role_dimensions=required_role_dimensions,
            )
        )
    clause_support = _clause_support(evidence, resolved) if evidence is not None else ()
    all_supported = bool(clause_support) and all(
        item.supported for item in clause_support
    )
    if not all_supported:
        blockers.append("not_all_critical_clauses_are_supported")

    plan: PlanHypothesis | None = None
    plan_digest: str | None = None
    if not blockers and binding is not None:
        reference_kind = dimensions.reference_kinds[0]
        if reference_kind is SemanticReferenceKind.PRIOR_STEP:
            blockers.append("single_step_canonical_path_cannot_reference_prior_step")
        else:
            selection_ids = roles[dimensions.selection_role]
            reference_ids = roles[dimensions.reference_role]
            containment_mode = dimensions.containment_modes[0]
            if dimensions.containment_role is not None:
                containment_ids = containment_ids_for_certificate
            elif containment_mode is SemanticContainmentMode.HOST_BBOX:
                containment_ids = containment_ids_for_certificate
            else:
                containment_ids = containment_ids_for_certificate
            step = EditStep(
                step_id="step_001",
                selection=Selection(
                    feature_ids=selection_ids,
                    cardinality=dimensions.cardinality_modes[0],
                ),
                material_mode=dimensions.material_modes[0],
                reference=Reference(
                    kind=reference_kind,
                    reference_ids=reference_ids,
                    placement=dimensions.placements[0],
                ),
                topology_class=dimensions.topology_classes[0],
                profile_transition=dimensions.profile_transitions[0],
                parameter_ids=dimensions.parameter_ids,
                containment=Containment(
                    mode=containment_mode,
                    reference_ids=containment_ids,
                ),
            )
            plan = PlanHypothesis(
                hypothesis_id="canonical_source",
                steps=(step,),
                uncertainties=(),
            )
            plan_digest = plan_sha256(plan)

    status = (
        CanonicalPlanStatus.READY_FOR_COMPILE
        if plan is not None and not blockers
        else CanonicalPlanStatus.BLOCKED
    )
    non_singleton = any(
        blocker.startswith("non_singleton_semantic_dimension:")
        for blocker in blockers
    )
    if status is CanonicalPlanStatus.READY_FOR_COMPILE:
        disposition = LocalDisposition.LOCAL_ACCEPT
    elif grounding.disposition is LocalDisposition.SOURCE_COPY or (
        grounding.exact_candidate_count == 1
        and (non_singleton or (clause_support and not all_supported))
    ):
        disposition = LocalDisposition.SOURCE_COPY
    else:
        disposition = LocalDisposition.HARD_ABSTAIN
    clause_support_payload = [
        {
            "clause_id": item.clause_id,
            "semantic_dimension": item.semantic_dimension,
            "expected_values": list(item.expected_values),
            "resolved_values": list(item.resolved_values),
            "value_quantifier": item.value_quantifier.value,
            "supported": item.supported,
        }
        for item in clause_support
    ]
    support_set_sha256 = (
        sha256_json(
            {
                "grounding_support_set_sha256": grounding.support_set_sha256,
                "resolved_semantic_dimensions": {
                    key: list(values) for key, values in sorted(resolved.items())
                },
                "critical_clause_support": clause_support_payload,
                "supported_plan_sha256s": (
                    [plan_digest]
                    if disposition is LocalDisposition.LOCAL_ACCEPT
                    and plan_digest is not None
                    else []
                ),
            }
        )
        if grounding.support_set_sha256 is not None
        else None
    )
    base_payload = {
        "contract": CANONICAL_PLAN_CONTRACT,
        "status": status.value,
        "disposition": disposition.value,
        "grounding_sha256": grounding_sha256,
        "dimension_certificate_sha256": dimension_sha256,
        "plan": plan_payload(plan) if plan is not None else None,
        "plan_sha256": plan_digest,
        "resolved_semantic_dimensions": {
            key: list(values) for key, values in sorted(resolved.items())
        },
        "parameter_units": [
            {"parameter_id": parameter_id, "unit": unit}
            for parameter_id, unit in dimensions.parameter_units
        ],
        "default_provenance": [
            {
                "semantic_dimension": item.semantic_dimension,
                "source": item.source,
                "canonical_values": list(item.canonical_values),
                "evidence_sha256": item.evidence_sha256,
            }
            for item in (evidence.default_provenance if evidence is not None else ())
        ],
        "critical_clause_support": clause_support_payload,
        "critical_clause_ids": [item.clause_id for item in clause_support],
        "all_critical_clauses_supported": all_supported,
        "support_set_sha256": support_set_sha256,
        "blockers": sorted(set(blockers)),
    }
    return CanonicalPlanCandidate(
        contract=CANONICAL_PLAN_CONTRACT,
        status=status,
        disposition=disposition,
        grounding_sha256=grounding_sha256,
        dimension_certificate_sha256=dimension_sha256,
        plan=plan,
        plan_sha256=plan_digest,
        resolved_semantic_dimensions=tuple(sorted(resolved.items())),
        parameter_units=dimensions.parameter_units,
        default_provenance=(
            evidence.default_provenance if evidence is not None else ()
        ),
        critical_clause_support=clause_support,
        all_critical_clauses_supported=all_supported,
        support_set_sha256=support_set_sha256,
        blockers=tuple(sorted(set(blockers))),
        content_sha256=sha256_json(base_payload),
    )


def verify_canonical_plan_candidate(
    value: CanonicalPlanCandidate,
    graph: DatumGraph,
    constraint: ConstraintIR,
    grounding: SourceGroundingResult,
    dimensions: SingletonSemanticDimensions,
    *,
    atlas: VisualAtlasPacket | None = None,
) -> None:
    """Recompute a canonical plan and every critical-clause support Boolean."""

    recomputed = build_canonical_plan_candidate(
        graph, constraint, grounding, dimensions, atlas=atlas
    )
    if value != recomputed:
        raise DatumArenaValidationError("canonical plan candidate does not recompute")


__all__ = [
    "AtlasSpec",
    "BindingRelationConstraint",
    "CANONICAL_PLAN_CONTRACT",
    "CandidateBinding",
    "CanonicalPlanCandidate",
    "CanonicalPlanStatus",
    "CardinalityMode",
    "ComparativeMetricBinding",
    "ConstraintEvidence",
    "ConstraintIR",
    "CONSTRAINT_IR_CONTRACT",
    "CriticalClauseSupport",
    "DATUM_GRAPH_CONTRACT",
    "DefaultProvenance",
    "DatumArenaValidationError",
    "DatumGraph",
    "DatumNode",
    "DatumRelation",
    "DatumRelationKind",
    "DatumSelector",
    "GROUNDING_CONTRACT",
    "GroundingStatus",
    "LocalDisposition",
    "MAX_ATLAS_LABELS",
    "MAX_BINDINGS",
    "MAX_GRAPH_NODES",
    "MAX_GRAPH_RELATIONS",
    "MAX_FULL_BINDING_SEARCH_SPACE",
    "ParsedClauseEvidence",
    "RankBand",
    "RankConstraint",
    "RankExtremum",
    "RelationQuantifier",
    "RoleOverlapPolicy",
    "RoleBinding",
    "SelectorAudit",
    "SelectorCardinality",
    "SelectorExclusion",
    "SingletonSemanticDimensions",
    "SourceDomainCertificate",
    "SourceDomainEvidence",
    "SourceGroundingResult",
    "SEMANTIC_RELATION_BRIDGE_CONTRACT",
    "SOURCE_RECORD_SCHEMA_CONTRACT",
    "UnconsumedModifier",
    "VISUAL_ATLAS_CONTRACT",
    "VisualAtlasPacket",
    "atlas_packet_payload",
    "build_canonical_plan_candidate",
    "build_datum_graph",
    "build_visual_atlas",
    "constraint_ir_payload",
    "canonical_plan_candidate_payload",
    "datum_graph_payload",
    "ground_constraint_ir",
    "grounding_result_payload",
    "parse_constraint_ir",
    "semantic_relation_bridge_payload",
    "source_record_schema_payload",
    "verify_canonical_plan_candidate",
    "verify_datum_graph",
    "verify_grounding_result",
    "verify_visual_atlas",
]
