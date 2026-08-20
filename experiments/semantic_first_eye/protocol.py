"""Frozen source-only cases and rubrics for the semantic-first eye ablation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from src.harnesses.neuralcad.semantic_interpretation import SemanticGeometryQuery

EXPERIMENT_ID: Final = "milestone22_semantic_first_eye_v1"
ARTIFACT_ROOT: Final = Path("experiments/semantic_first_eye/artifacts") / EXPERIMENT_ID
REPORT_ROOT: Final = Path("reports/semantic-first-eye-v1")


@dataclass(frozen=True)
class Case:
    label: str
    title: str
    request_id: str
    instruction: str
    source_step: str
    expected_query: SemanticGeometryQuery
    human_semantic_check: tuple[str, ...]


CASES: Final = (
    Case(
        label="spanner-cutout",
        title="Spanner main-cutout shallowing",
        request_id="B7A2N74ZJBF9MZHU_1770166308.11235",
        instruction=(
            "If this is a spanner, the main cutout is too deep which is weakening "
            'the tool. Make the cutout shallower by 10mm, but keep the "size" of '
            "the spanner the same - meaning the parallel surfaces remain 20mm apart."
        ),
        source_step=(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770166417.8141372.step"
        ),
        expected_query=SemanticGeometryQuery.PLANAR_RECESS,
        human_semantic_check=(
            "Recognize the open jaw as the spanner's main cutout, not an arbitrary hole.",
            "Retain the 20 mm parallel jaw opening while moving the cutout depth by 10 mm.",
        ),
    ),
    Case(
        label="blade-long-edge",
        title="Blade unmatched long-edge radius",
        request_id="F332D3FXML85WLR2_1770204558.429523",
        instruction=(
            "One of the long edges of the blade does not have a radius. Add radius "
            "to that long edge R=0,635cm"
        ),
        source_step=(
            "data/edit_192_external/breps/F332D3FXML85WLR2_1770204569.6643417.step"
        ),
        expected_query=SemanticGeometryQuery.LONG_EDGE,
        human_semantic_check=(
            "Compare all long blade edges rather than selecting the first long edge.",
            "Select the peer that lacks the already-present rounding and use R6.35 mm.",
        ),
    ),
    Case(
        label="volcano-nozzle",
        title="Volcano nozzle threaded-region shortening",
        request_id="B7A2N74ZJBF9MZHU_1770169718.2982779",
        instruction=(
            "Reduce overall height of Nozzle Volcano part by 1mm, reduction should "
            "be made in threaded area."
        ),
        source_step=(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169768.2317266.step"
        ),
        expected_query=SemanticGeometryQuery.THREADED_REGION,
        human_semantic_check=(
            "Identify the nozzle component by its mechanical form inside the assembly.",
            "Shorten the threaded terminal region by 1 mm, not the heater block or tip.",
        ),
    ),
    Case(
        label="whistle-missing-radii",
        title="Whistle opposite-side missing radii",
        request_id="F332D3FXML85WLR2_1770208282.204381",
        instruction=(
            "Left side of the whistle is missing radii. Add radii to the edges of "
            "the bigger part of the whistle. Radii must be same as the ones on the "
            "other side"
        ),
        source_step=(
            "data/edit_192_external/breps/F332D3FXML85WLR2_1770208308.4968238.step"
        ),
        expected_query=SemanticGeometryQuery.OPPOSITE_SIDE_CORRESPONDENCE,
        human_semantic_check=(
            "See the large-body asymmetry: one side is rounded and its peer is sharp.",
            "Transfer the existing radius relation instead of inventing a new value.",
        ),
    ),
    Case(
        label="bracket-hole-chamfer",
        title="Bracket fitting-hole edge chamfers",
        request_id="ZK22J6VYRKQ2RTFD_1758875163.609787",
        instruction="Add 0.2 mm chamfer to the hole edges to improve fitting.",
        source_step=(
            "data/edit_192_external/breps/ZK22J6VYRKQ2RTFD_1758875194.249227.step"
        ),
        expected_query=SemanticGeometryQuery.THROUGH_HOLE,
        human_semantic_check=(
            "Interpret holes as complete cylindrical through-hole features.",
            "Bind their circular boundary edges, not every circular edge in the model.",
        ),
    ),
    Case(
        label="lever-extension",
        title="Front-projecting lever extension",
        request_id="B7A2N74ZJBF9MZHU_1770174133.012106",
        instruction=(
            "Prolong black lever sticking out to the front by 5cm for better "
            "manipulation."
        ),
        source_step=(
            "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770174182.8249135.step"
        ),
        expected_query=SemanticGeometryQuery.PROTRUDING_COMPONENT,
        human_semantic_check=(
            "Infer the lever from its slender protruding function even when color is absent.",
            "Extend its outward terminal face by 50 mm rather than translating the assembly.",
        ),
    ),
)
