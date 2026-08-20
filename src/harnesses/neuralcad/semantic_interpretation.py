"""Handle-free scene interpretation before deterministic target expansion.

The VLM-facing models in this module describe *what* the requester means.  They
cannot name B-rep topology.  A separate local geometry adapter later translates
the selected query into source-frozen candidate groups.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import Field, model_validator

from .active_perception import CanonicalViewEvidence
from .models import StrictModel

_PRIVATE_TOPOLOGY_TOKEN = re.compile(
    r"\b(?:solid|face|edge):\d{4}:[0-9a-f]{10}\b",
    re.IGNORECASE,
)


class SemanticDecisionClass(StrEnum):
    """Why the request needs interpretation rather than requester input."""

    EXPLICIT = "explicit"
    SEMANTIC_RESOLUTION = "semantic_resolution"
    DELEGATED_DISCRETION = "delegated_discretion"
    MISSING_REQUIRED_DECISION = "missing_required_decision"


class SemanticGeometryQuery(StrEnum):
    """Small generic vocabulary accepted by deterministic geometry expanders."""

    PLANAR_RECESS = "planar_recess"
    EDGE_FINISH_REPLACEMENT = "edge_finish_replacement"
    REFERENCE_HOLE_PATTERN = "reference_hole_pattern"
    FLANGE_HOST = "flange_host"
    PROFILE_REPLACEMENT = "profile_replacement"
    SLOT_PERIMETER = "slot_perimeter"
    ALL_EDGES = "all_edges"
    LONG_EDGE = "long_edge"
    THREADED_REGION = "threaded_region"
    OPPOSITE_SIDE_CORRESPONDENCE = "opposite_side_correspondence"
    MATCHING_EDGE_FINISH = "matching_edge_finish"
    THROUGH_HOLE = "through_hole"
    PROTRUDING_COMPONENT = "protruding_component"
    FREEFORM_REGION = "freeform_region"


class SemanticHypothesis(StrictModel):
    """One handle-free interpretation of the requested semantic target."""

    hypothesis_id: str = Field(pattern=r"^SH\d{2}$")
    target_kind: Literal[
        "component",
        "face_region",
        "edge_family",
        "feature_family",
    ]
    target_role: str = Field(min_length=1)
    geometry_query: SemanticGeometryQuery
    visual_cues: tuple[str, ...] = Field(min_length=1, max_length=6)
    relation_cues: tuple[str, ...] = Field(default=(), max_length=6)
    focus_instruction: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def reject_private_topology(self) -> SemanticHypothesis:
        text = "\n".join(
            (
                self.target_role,
                *self.visual_cues,
                *self.relation_cues,
                self.focus_instruction,
            )
        )
        if _PRIVATE_TOPOLOGY_TOKEN.search(text):
            raise ValueError("Semantic hypothesis retained private source topology")
        return self


class SemanticInterpretationRequest(StrictModel):
    """Handle-free source evidence supplied before candidate generation."""

    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    canonical_views: tuple[CanonicalViewEvidence, ...] = Field(default=(), max_length=7)
    solid_count: int = Field(ge=1)
    face_count: int = Field(ge=1)
    edge_count: int = Field(ge=1)

    @model_validator(mode="after")
    def reject_private_topology(self) -> SemanticInterpretationRequest:
        if _PRIVATE_TOPOLOGY_TOKEN.search(self.instruction):
            raise ValueError("Semantic request retained private source topology")
        return self


class SemanticInterpretation(StrictModel):
    """Source-bound semantic reading produced before candidate generation."""

    request_id: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    decision_class: SemanticDecisionClass
    hypotheses: tuple[SemanticHypothesis, ...] = Field(min_length=1, max_length=3)
    rationale: str = Field(min_length=1)
    requester_question: str | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> SemanticInterpretation:
        if (self.decision_class == SemanticDecisionClass.MISSING_REQUIRED_DECISION) != (
            self.requester_question is not None
        ):
            raise ValueError(
                "Only a missing required decision carries a requester question"
            )
        if _PRIVATE_TOPOLOGY_TOKEN.search(self.rationale):
            raise ValueError("Semantic rationale retained private source topology")
        return self


class SemanticInterpreter(Protocol):
    """True-external seam for semantic scene interpretation by a VLM."""

    name: str

    def interpret(
        self,
        request: SemanticInterpretationRequest,
    ) -> SemanticInterpretation: ...
