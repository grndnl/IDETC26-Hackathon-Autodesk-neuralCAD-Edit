"""Compact source-only evidence for semantic CAD planning."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Literal

from pydantic import Field, JsonValue

from .bore_families import PLANNER_FAMILY_LIMIT, bore_family_payload
from .candidate_groups import planner_candidate_group_payload
from .periodicity import PLANNER_PERIODIC_LIMIT, periodic_family_payload
from .solid_repetition import (
    PLANNER_REPETITION_LIMIT,
    solid_repetition_payload,
    source_solid_repetition_families,
)
from .protrusion import (
    ELONGATED_ASPECT_RATIO,
    elongated_payload,
    protrusion_payload,
    source_protrusion_analysis,
)
from .step_appearance import (
    PLANNER_APPEARANCE_LIMIT,
    appearance_payload,
    snapshot_appearance,
)
from .models import (
    CheckIssue,
    ClarificationContract,
    EditTask,
    GeometricFeature,
    GroundedEditTask,
    InteractionReason,
    SceneSnapshot,
    StrictModel,
)
from .semantic_interpretation import SemanticInterpretation
from .target_contract import SemanticTargetContract

InventoryMode = Literal["full", "compact"]


class PlannerPromptEvidence(StrictModel):
    """One model-ready prompt plus the source images attached to it."""

    user_prompt: str = Field(min_length=1)
    image_paths: tuple[str, ...] = ()
    inventory_mode: InventoryMode
    inventory_characters: int = Field(ge=1)
    source_feature_count: int = Field(ge=0)
    transmitted_solid_groups: int = Field(ge=0)


def build_planner_prompt_evidence(
    task: EditTask,
    snapshot: SceneSnapshot,
    feedback: tuple[CheckIssue, ...],
    response_schema: dict[str, Any],
    *,
    inventory_mode: InventoryMode,
) -> PlannerPromptEvidence:
    """Build prompt evidence without exposing reference-edit geometry."""

    inventory = build_source_inventory(task, snapshot, mode=inventory_mode)
    serialized_inventory = json.dumps(
        inventory,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    feedback_payload = (
        json.dumps(
            [
                issue.model_dump(
                    mode="json",
                    exclude={"source_view_paths", "candidate_view_paths"},
                )
                for issue in feedback
            ],
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        if feedback
        else "None; this is the first attempt."
    )
    view_policy = (
        "SOURCE VIEW POLICY\n"
        "The attached source views are for semantic target and orientation recognition "
        "only. Never estimate dimensions, counts, radii, or tolerances from pixels. "
        "Use explicit instruction values and the deterministic inventory for numbers."
        if snapshot.views
        else "SOURCE VIEW POLICY\nNo source images are attached to this planning call."
    )
    raw_target_contract = (
        task.grounding.target_contract
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("semantic_target_contract")
    )
    if isinstance(raw_target_contract, dict):
        raw_target_contract = SemanticTargetContract.model_validate(
            raw_target_contract
        ).model_dump(mode="json")
    target_contract_section = (
        "SEMANTIC TARGET CONTRACT\n"
        + json.dumps(
            raw_target_contract,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\nTreat its selected group and compatible operations as immutable."
        if isinstance(raw_target_contract, dict)
        else "SEMANTIC TARGET CONTRACT\nNone."
    )
    raw_semantic_interpretation = (
        task.grounding.interpretation
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("semantic_interpretation")
    )
    if isinstance(raw_semantic_interpretation, dict):
        raw_semantic_interpretation = SemanticInterpretation.model_validate(
            raw_semantic_interpretation
        ).model_dump(mode="json")
    semantic_interpretation_section = (
        "SEMANTIC SCENE INTERPRETATION\n"
        + json.dumps(
            raw_semantic_interpretation,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\nUse this handle-free visual hypothesis to understand the target role; "
        "exact candidate groups and deterministic selectors remain authoritative."
        if isinstance(raw_semantic_interpretation, dict)
        else "SEMANTIC SCENE INTERPRETATION\nNone."
    )
    raw_clarification_contract = task.metadata.get("clarification_contract")
    if isinstance(raw_clarification_contract, dict):
        raw_clarification_contract = ClarificationContract.model_validate(
            raw_clarification_contract
        )
    if isinstance(raw_clarification_contract, ClarificationContract):
        has_design_constraints = any(
            constraint.reason == InteractionReason.DESIGN_CHOICE
            for constraint in raw_clarification_contract.constraints
        )
        clarification_instruction = (
            "Copy every answer_text verbatim into each proposed plan's constraints "
            "and into the EditContract hard_constraints; requester answers are "
            "immutable."
            if has_design_constraints
            else "The selected target option is immutable and is enforced separately."
        )
        clarification_contract_section = (
            "REQUESTER CLARIFICATION CONTRACT\n"
            + json.dumps(
                raw_clarification_contract.model_dump(mode="json"),
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
            + clarification_instruction
        )
    else:
        clarification_contract_section = "REQUESTER CLARIFICATION CONTRACT\nNone."
    prompt = "\n\n".join(
        (
            f"EDIT INSTRUCTION\n{task.instruction}",
            semantic_interpretation_section,
            target_contract_section,
            clarification_contract_section,
            "SOURCE-ONLY CAD INVENTORY\n" + serialized_inventory,
            view_policy,
            "STRUCTURED FEEDBACK FROM PRIOR ATTEMPT\n" + feedback_payload,
            "RESPONSE JSON SCHEMA\n"
            + json.dumps(
                response_schema,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
    )
    prompt = redact_private_topology(prompt, snapshot)
    groups = inventory.get("solid_groups", [])
    return PlannerPromptEvidence(
        user_prompt=prompt,
        image_paths=tuple(view.path for view in snapshot.views),
        inventory_mode=inventory_mode,
        inventory_characters=len(serialized_inventory),
        source_feature_count=len(snapshot.features),
        transmitted_solid_groups=len(groups) if isinstance(groups, list) else 0,
    )


def redact_private_topology(text: str, snapshot: SceneSnapshot) -> str:
    """Remove exact source handles at the final model-prompt boundary."""

    redacted = text
    for handle in sorted(
        (feature.handle for feature in snapshot.features),
        key=len,
        reverse=True,
    ):
        redacted = redacted.replace(handle, "<private-topology>")
    if any(feature.handle in redacted for feature in snapshot.features):
        raise ValueError("Model prompt retained private source topology")
    return redacted


def build_source_inventory(
    task: EditTask,
    snapshot: SceneSnapshot,
    *,
    mode: InventoryMode,
) -> dict[str, JsonValue]:
    """Return either the historical full dump or compact solid-centric evidence."""

    if mode == "full":
        features: list[dict[str, JsonValue]] = []
        for feature in snapshot.features:
            features.append(
                feature.model_dump(
                    mode="json",
                    exclude={"handle", "owner_solid_handles"},
                )
            )
        payload: dict[str, JsonValue] = {
            "coordinate_units": snapshot.coordinate_units,
            "semantic_component_names_available": (
                snapshot.semantic_component_names_available
            ),
            "parametric_feature_history_available": (
                snapshot.parametric_feature_history_available
            ),
            "summary": snapshot.summary.model_dump(mode="json"),
            "features_without_topology_handles": features,
        }
        payload.update(_bore_family_evidence(snapshot))
        payload.update(_periodic_family_evidence(snapshot))
        payload.update(_solid_repetition_evidence(snapshot))
        payload.update(_appearance_evidence(snapshot))
        payload.update(_protrusion_evidence(snapshot))
        return payload
    return _compact_inventory(task, snapshot)


def _bore_family_evidence(snapshot: SceneSnapshot) -> dict[str, JsonValue]:
    """Return the ranked, capped coaxial-family block, or nothing at all.

    The key is omitted rather than emitted empty so that a part without a single
    coaxial cylinder pair produces a byte-identical inventory.
    """

    families = bore_family_payload(snapshot.bore_families, limit=PLANNER_FAMILY_LIMIT)
    if not families:
        return {}
    return {
        "coaxial_cylinder_families": families,
        "coaxial_cylinder_families_note": (
            "Each entry is a set of cylindrical faces of one source solid that "
            "share a single axis line and a single radius. surface_role is "
            "'bore' when material lies outside the surface and 'boss' when it "
            "lies inside. A point on the axis is axis_point_xyz_mm + t * "
            "axis_direction_xyz; occupied_axis_intervals give the [t_start, "
            "t_end] the faces occupy, and gaps give the unoccupied intervals "
            "between them with their endpoints written out in full. At most "
            f"{PLANNER_FAMILY_LIMIT} families are listed, separated families "
            "first, then widest. A family with a non-zero gap is a broken run "
            "of coaxial surfaces; a request naming a connecting, joining, or "
            "bridging feature across it is asking for material added in that "
            "gap, not for a cut through it, because the gap is already empty."
        ),
    }


def _periodic_family_evidence(snapshot: SceneSnapshot) -> dict[str, JsonValue]:
    """Return the ranked, capped repeated-feature block, or nothing at all.

    Omitted rather than emitted empty so a part with no exact pattern produces a
    byte-identical inventory.
    """

    families = periodic_family_payload(
        snapshot.periodic_families, limit=PLANNER_PERIODIC_LIMIT
    )
    if not families:
        return {}
    return {
        "periodic_feature_families": families,
        "periodic_feature_families_note": (
            "Each entry is a set of identical circular edges of the source that "
            "repeat exactly. kind 'rotational' gives order (the fold count in a "
            "full turn), pitch_deg, and phase_deg measured from "
            "reference_direction_xyz about axis_direction_xyz; kind 'linear' "
            "gives the instance count and pitch_mm along axis_direction_xyz. "
            "These counts are measured, not estimated: use them instead of "
            f"counting instances in a rendered view. At most "
            f"{PLANNER_PERIODIC_LIMIT} families are listed, highest order first."
        ),
    }


def _compact_inventory(
    task: EditTask,
    snapshot: SceneSnapshot,
) -> dict[str, JsonValue]:
    solids = [feature for feature in snapshot.features if feature.kind == "solid"]
    marker_by_handle = _planner_marker_map(task)
    feature_by_handle = {feature.handle: feature for feature in snapshot.features}
    grouped: dict[str, list[tuple[str, GeometricFeature]]] = {}
    group_payloads: dict[str, dict[str, JsonValue]] = {}
    for index, solid in enumerate(solids, start=1):
        signature_payload: dict[str, JsonValue] = {
            "geometry_type": solid.geometry_type,
            "bbox_size_xyz_mm": list(solid.bbox_size_xyz_mm),
            "volume_mm3_each": solid.volume_mm3,
            "face_count_each": solid.face_count,
        }
        signature = json.dumps(
            signature_payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        grouped.setdefault(signature, []).append((f"S{index:03d}", solid))
        group_payloads[signature] = signature_payload

    solid_groups: list[dict[str, JsonValue]] = []
    ordered_groups = sorted(
        grouped.items(),
        key=lambda item: item[1][0][0],
    )
    for group_index, (signature, members) in enumerate(ordered_groups, start=1):
        instances: list[dict[str, JsonValue]] = []
        for source_ref, solid in members:
            instance: dict[str, JsonValue] = {
                "source_ref": source_ref,
                "center_xyz_mm": list(solid.center_xyz_mm),
            }
            marker_id = marker_by_handle.get(solid.handle)
            if marker_id is not None:
                instance["view_marker"] = marker_id
            instances.append(instance)
        solid_groups.append(
            {
                "group_ref": f"G{group_index:03d}",
                "count": len(members),
                **group_payloads[signature],
                "instances": instances,
            }
        )

    solid_ref_by_handle = _solid_reference_map(snapshot)
    marked_features: list[dict[str, JsonValue]] = []
    for handle, marker_id in sorted(
        marker_by_handle.items(),
        key=lambda item: item[1],
    ):
        feature = feature_by_handle.get(handle)
        if feature is None:
            continue
        record: dict[str, JsonValue] = {
            "view_marker": marker_id,
            "kind": feature.kind,
            "geometry_type": feature.geometry_type,
            "center_xyz_mm": list(feature.center_xyz_mm),
            "bbox_size_xyz_mm": list(feature.bbox_size_xyz_mm),
        }
        if feature.volume_mm3 is not None:
            record["volume_mm3"] = feature.volume_mm3
        if feature.area_mm2 is not None:
            record["area_mm2"] = feature.area_mm2
        if feature.length_mm is not None:
            record["length_mm"] = feature.length_mm
        if feature.radius_mm is not None:
            record["radius_mm"] = feature.radius_mm
        if feature.direction_xyz is not None:
            record["direction_xyz"] = list(feature.direction_xyz)
        owner_refs = [
            solid_ref_by_handle[owner]
            for owner in feature.owner_solid_handles
            if owner in solid_ref_by_handle
        ]
        if owner_refs:
            record["owner_source_refs"] = owner_refs
        marked_features.append(record)

    radius_counts = Counter(
        feature.radius_mm
        for feature in snapshot.features
        if feature.kind == "edge" and feature.radius_mm is not None
    )
    radius_groups = [
        {"radius_mm": radius, "count": count}
        for radius, count in sorted(
            radius_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:24]
    ]
    candidate_groups = planner_candidate_group_payload(
        task,
        snapshot,
        marker_by_handle,
    )
    inventory: dict[str, JsonValue] = {
        "representation": "solid_groups_with_exact_candidate_targets_v2",
        "coordinate_units": snapshot.coordinate_units,
        "semantic_component_names_available": (
            snapshot.semantic_component_names_available
        ),
        "parametric_feature_history_available": (
            snapshot.parametric_feature_history_available
        ),
        "summary": snapshot.summary.model_dump(mode="json"),
        "solid_groups": solid_groups,
        "marked_features": marked_features,
        "candidate_target_groups": candidate_groups,
        "surface_aggregates": {
            "face_geometry_counts": snapshot.summary.face_geometry_counts,
            "edge_geometry_counts": snapshot.summary.edge_geometry_counts,
            "most_common_circular_edge_radii": radius_groups,
        },
        "attached_source_view_names": [view.name for view in snapshot.views],
        "omitted_from_planner": (
            "Per-face and per-edge records. The deterministic compiler retains the "
            "complete source snapshot and resolves exact handles after planning. "
            "When candidate_target_groups are present, select them through "
            "target_selector.candidate_group_ids; never recreate their hidden members."
        ),
    }
    inventory.update(_bore_family_evidence(snapshot))
    inventory.update(_periodic_family_evidence(snapshot))
    inventory.update(_solid_repetition_evidence(snapshot))
    inventory.update(_appearance_evidence(snapshot))
    inventory.update(_protrusion_evidence(snapshot))
    return inventory


def _solid_reference_map(snapshot: SceneSnapshot) -> dict[str, str]:
    """Return the public ``S001``-style reference of each solid, in table order."""

    return {
        solid.handle: f"S{index:03d}"
        for index, solid in enumerate(
            (feature for feature in snapshot.features if feature.kind == "solid"),
            start=1,
        )
    }


def _solid_repetition_evidence(snapshot: SceneSnapshot) -> dict[str, JsonValue]:
    """Return the ranked, capped repeated-solid block, or nothing at all.

    ``solid_groups`` groups solids by an axis-aligned signature, so a rotated
    instance can never join its own family there.  This block sits beside it and
    changes nothing that already reads it.  The key is omitted rather than
    emitted empty so a part with no repeated solid keeps a byte-identical
    inventory.
    """

    families = source_solid_repetition_families(
        snapshot.source_path, snapshot.source_sha256
    )
    payload = solid_repetition_payload(
        families,
        _solid_reference_map(snapshot),
        limit=PLANNER_REPETITION_LIMIT,
    )
    if not payload:
        return {}
    return {
        "repeated_solid_families": payload,
        "repeated_solid_families_note": (
            "Each entry names solids of this source that are instances of one "
            "repeated feature, matched either by rigid congruence or by sharing "
            "a rotation axis and radial extent. existing_angles_deg are the "
            "measured positions of those instances about "
            "rotation_axis_direction_xyz through rotation_axis_point_xyz_mm, and "
            "placement_by_added_count states where a further n instances belong "
            "and the residual asymmetry each choice leaves. These are measured "
            "placements, not estimates from a rendered view. At most "
            f"{PLANNER_REPETITION_LIMIT} families are listed, largest first."
        ),
    }


def _appearance_evidence(snapshot: SceneSnapshot) -> dict[str, JsonValue]:
    """Return the ranked, capped measured-appearance block, or nothing at all.

    Every one of the 48 public sources declares colour and the harness discarded
    all of it, so an appearance claim about a part -- the model's or the
    requester's -- could not be checked against anything.  This block is that
    check.  It exists to refute a false statement about how a solid looks, not
    to select solids by colour.

    That distinction is measured, not stylistic.  Request 22 says "black lever",
    38 of the coffee machine's 56 solids are black, and the solid the
    ground-truth edit moves is none of them: it is the portafilter handle at
    sRGB (245, 245, 246).  Choosing candidates by the request's colour word
    would have discarded the right answer.  Reading the published number tells a
    later stage that the sentence "TG08 is the narrow black lever" is false,
    because TG08 measures (251, 250, 245).

    Solids are grouped by colour rather than listed one per line, so the block
    costs a handful of entries on a part with any number of solids.  The key is
    omitted rather than emitted empty so a genuinely colourless source keeps a
    byte-identical inventory.
    """

    appearance = snapshot_appearance(snapshot)
    if not appearance.carries_color:
        return {}
    payload = appearance_payload(
        appearance,
        _solid_reference_map(snapshot),
        limit=PLANNER_APPEARANCE_LIMIT,
    )
    if not payload:
        return {}
    return {
        "solid_appearance_srgb": payload,
        "solid_appearance_srgb_note": (
            "Each entry is one colour the source STEP file itself declares, "
            "measured from its presentation entities rather than estimated from "
            "a rendered view, with the solids that carry it. srgb_0_255 is the "
            "sRGB triple and color_name is a deterministic name for it. Use "
            "this to verify or refute a statement about how a part looks. Do "
            "not use it to choose a target from a colour word in the request: "
            "requesters describe the physical product, and on the measured "
            "cases the object a colour adjective names in prose is often not "
            "the object that carries that colour in the file. At most "
            f"{PLANNER_APPEARANCE_LIMIT} colours are listed, most solids first. "
            "Solids absent from every entry carry no colour in the file."
        ),
    }


PLANNER_ELONGATED_LIMIT = 4
"""Cap on the elongated solids transmitted per axis, most slender first."""


def _protrusion_evidence(snapshot: SceneSnapshot) -> dict[str, JsonValue]:
    """Return the per-direction protrusion block, or nothing at all.

    "Prolong black lever sticking out to the front by 5cm" was answered with a
    3.53 mm^2 tab face because nothing published which solid sticks out.  The
    inventory gives each solid a bounding-box *size* and a centre of mass, from
    which "which one reaches past the others" cannot be recovered: the box
    endpoints are missing.  This block supplies them in the only form a reader
    needs, ranked along the six axis directions.

    It states a measurement and nothing more.  It does not know which direction
    a requester calls "front", it does not score candidates, and a target that
    contradicts it is not thereby wrong.  The key is omitted rather than emitted
    empty so a single-solid part, or a part whose solids are all flush, keeps a
    byte-identical inventory.
    """

    reference_by_handle = _solid_reference_map(snapshot)
    if len(reference_by_handle) < 2:
        return {}
    analysis = source_protrusion_analysis(
        snapshot.source_path,
        snapshot.source_sha256,
    )
    directions = protrusion_payload(analysis, reference_by_handle)
    if not directions:
        return {}
    payload: dict[str, JsonValue] = {
        "directional_protrusions": directions,
        "directional_protrusions_note": (
            "One entry per axis direction of the source coordinate system. "
            "part_limit_mm is the coordinate the part reaches in that "
            "direction. farthest_by_extent_source_refs ranks solids by how far "
            "their bounding box reaches; farthest_by_centroid_source_refs ranks "
            "them by centre of mass. farthest_solid is the leading solid, with "
            "lead_over_next_mm - how much farther its bounding box reaches than "
            "the next solid's - and its own box. A large lead on a slender box "
            "is a part sticking out; a large lead on a box as wide as the part "
            "is just the largest panel. These are measured coordinates, not "
            "estimates from a rendered view. A camera name is not a human's "
            "sense of front, back, top, or bottom: decide which direction the "
            "request means from the views, then read the solids off here."
        ),
    }
    elongated = elongated_payload(
        analysis,
        reference_by_handle,
        limit_per_axis=PLANNER_ELONGATED_LIMIT,
    )
    if elongated:
        payload["elongated_solids"] = elongated
        payload["elongated_solids_note"] = (
            "Solids whose longest bounding-box side is at least "
            f"{ELONGATED_ASPECT_RATIO} times the next longest, grouped by the "
            "axis they are long along and listed most slender first. A lever, "
            "rod, pin, shaft, or handle is elongated; a plate or a housing is "
            "not. count is the full size of each axis group; at most "
            f"{PLANNER_ELONGATED_LIMIT} members of each are named. Read each "
            "named solid's dimensions from its entry in solid_groups."
        )
    return payload


def _planner_marker_map(task: EditTask) -> dict[str, str]:
    raw = (
        task.grounding.planner_markers
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("planner_markers")
    )
    if not isinstance(raw, (list, tuple)):
        return {}
    output: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        marker_id = item.get("marker_id")
        handle = item.get("handle")
        if isinstance(marker_id, str) and isinstance(handle, str):
            output[handle] = marker_id
    return output
