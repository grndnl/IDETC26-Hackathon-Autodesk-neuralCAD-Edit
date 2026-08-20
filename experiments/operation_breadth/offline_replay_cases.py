"""Analyst-authored request-clause audit for the Batch B offline replay."""

from __future__ import annotations

from typing import Any


OBLIGATIONS: dict[str, list[dict[str, Any]]] = {
    "heatbreak-chamfer": [
        {"obligation_id": "O1", "requirement": "Target the main Heatbreak cylinder."},
        {"obligation_id": "O2", "requirement": "Chamfer its lower cylinder edge."},
        {
            "obligation_id": "O3",
            "requirement": "Match the existing upper chamfer size exactly.",
        },
    ],
    "nozzle-shorten": [
        {"obligation_id": "O1", "requirement": "Reduce total height by exactly 1 mm."},
        {
            "obligation_id": "O2",
            "requirement": "Take the reduction from the threaded area.",
        },
    ],
    "mounting-redesign": [
        {
            "obligation_id": "O1",
            "requirement": "Identify the Cyclops Plus rear mounting system.",
        },
        {
            "obligation_id": "O2",
            "requirement": "Replace the three-point layout with four points.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Match the Cyclops Aqua Block mounting design.",
            "status": "blocked",
            "blocker": "The plan did not establish a feature correspondence or executable dimensions.",
            "clarification_question": "Provide the four target hole centers and hole profile, or identify reusable Aqua Block source features.",
        },
    ],
    "whistle-rounding": [
        {
            "obligation_id": "O1",
            "requirement": "Target the unrounded left side of the larger whistle body.",
        },
        {
            "obligation_id": "O2",
            "requirement": "Round the corresponding larger-body edges.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Match the radii already present on the opposite side.",
        },
    ],
    "whistle-rope-ring": [
        {
            "obligation_id": "O1",
            "requirement": "Add an external circular rope attachment.",
        },
        {
            "obligation_id": "O2",
            "requirement": "Use 40 mm outside diameter and a concentric 20 mm hole.",
        },
        {"obligation_id": "O3", "requirement": "Use 30 mm axial thickness."},
        {
            "obligation_id": "O4",
            "requirement": "Make the ring tangent to the larger vertical whistle surface.",
        },
        {
            "obligation_id": "O5",
            "requirement": "Keep its hole axis parallel to and center it on that surface.",
        },
    ],
    "whistle-rebuild": [
        {
            "obligation_id": "O1",
            "requirement": "Level the protruding side step with its neighbor.",
        },
        {
            "obligation_id": "O2",
            "requirement": "Remove every existing chamfer and radius.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Apply R20 to horizontal transition edges.",
        },
        {"obligation_id": "O4", "requirement": "Apply R5 to all other intended edges."},
    ],
    "bracket-hole-chamfer": [
        {"obligation_id": "O1", "requirement": "Identify the bracket hole rim edges."},
        {
            "obligation_id": "O2",
            "requirement": "Apply a 0.2 mm chamfer to those edges.",
        },
    ],
    "bracket-rib": [
        {"obligation_id": "O1", "requirement": "Add one reinforcing rib."},
        {
            "obligation_id": "O2",
            "requirement": "Use the requested 1.5 mm rib dimension.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Place and orient the rib on the structural load path that needs support.",
            "status": "blocked",
            "blocker": "The request and plan provide no load path, weak junction, rib height, or endpoints.",
            "clarification_question": "Which two bracket regions should the 1.5 mm rib connect and support?",
        },
    ],
    "bracket-hole-grooves": [
        {"obligation_id": "O1", "requirement": "Add a 1.7 mm connecting hole."},
        {
            "obligation_id": "O2",
            "requirement": "Apply 0.1 mm grip grooves that prevent slipping.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Locate the connecting hole in the intended mechanical connection.",
            "status": "blocked",
            "blocker": "No connection location or mating-part relation is identified.",
            "clarification_question": "Where should the 1.7 mm connecting hole be centered, and which surfaces receive the grip grooves?",
        },
    ],
    "lever-extension": [
        {
            "obligation_id": "O1",
            "requirement": "Identify the black front-projecting lever.",
        },
        {
            "obligation_id": "O2",
            "requirement": "Extend its free front end by exactly 50 mm.",
        },
        {
            "obligation_id": "O3",
            "requirement": "Preserve its cross-section and attachment.",
        },
    ],
    "button-pair": [
        {
            "obligation_id": "O1",
            "requirement": "Copy the existing front-panel button twice.",
        },
        {"obligation_id": "O2", "requirement": "Place one copy above and one below."},
        {
            "obligation_id": "O3",
            "requirement": "Keep all three approximately equally spaced.",
        },
        {
            "obligation_id": "O4",
            "requirement": "Preserve the existing horizontal button geometry.",
        },
    ],
    "coffee-opening": [
        {
            "obligation_id": "O1",
            "requirement": "Cut an opening in the lower back of the machine.",
        },
        {"obligation_id": "O2", "requirement": "Use a 200 mm by 100 mm opening."},
        {"obligation_id": "O3", "requirement": "Cut to 30 mm depth."},
        {"obligation_id": "O4", "requirement": "Round all corners to 10 mm radius."},
        {
            "obligation_id": "O5",
            "requirement": "Use approximately equal bottom and side margins.",
        },
    ],
}


STEP_COVERAGE: dict[str, dict[str, list[str]]] = {
    "heatbreak-chamfer": {
        "step_01_chamfer_heatbreak_lower_main_cylinder": ["O1", "O2", "O3"]
    },
    "nozzle-shorten": {"shorten_threaded_nozzle_by_1mm": ["O1", "O2"]},
    "mounting-redesign": {"blocked_mounting_pattern_definition": ["O1"]},
    "whistle-rounding": {
        "fillet_large_body_left_longitudinal_edges": ["O1", "O2", "O3"]
    },
    "whistle-rope-ring": {"add_rope_attachment_ring": ["O1", "O2", "O3", "O4", "O5"]},
    "whistle-rebuild": {"S1_level_side_step": ["O1"]},
    "bracket-hole-chamfer": {
        "chamfer_primary_hole_rims_radius_1_3": ["O1", "O2"],
        "chamfer_primary_hole_rims_radius_1_4": ["O1", "O2"],
    },
    "bracket-rib": {"add_reinforcing_rib": ["O1", "O2"]},
    "bracket-hole-grooves": {"cut_central_connecting_hole_d1p7": ["O1"]},
    "lever-extension": {"extend_front_lever_50mm": ["O1", "O2", "O3"]},
    "button-pair": {
        "copy_existing_button_pair": ["O1", "O2", "O3", "O4"],
        "union_copied_buttons_to_front_panel": [],
    },
    "coffee-opening": {
        "cut_rear_opening_horizontal_core": ["O1", "O2", "O3", "O5"],
        "cut_rear_opening_vertical_core": ["O1", "O2", "O3", "O5"],
        "cut_rear_opening_lower_left_corner": ["O4"],
        "cut_rear_opening_lower_right_corner": ["O4"],
        "cut_rear_opening_upper_left_corner": ["O4"],
        "cut_rear_opening_upper_right_corner": ["O4"],
    },
}


TARGET_AUDIT_LABELS = {
    "heatbreak-chamfer",
    "whistle-rounding",
    "whistle-rope-ring",
    "bracket-hole-chamfer",
    "lever-extension",
    "button-pair",
    "coffee-opening",
}
