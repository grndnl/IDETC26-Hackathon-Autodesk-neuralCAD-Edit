"""Focused tests for source-only finish-anchor completion."""

from __future__ import annotations

from pathlib import Path
import unittest

import cadquery as cq

from src.harnesses.neuralcad.finish_anchor_completion import (
    find_exterior_cylindrical_finish_anchors,
)
from src.harnesses.neuralcad.semantic_operations import expand_edge_finish_targets

WHISTLE_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "edit_192_external"
    / "breps"
    / "F332D3FXML85WLR2_1770208405.1848786.step"
)
WHISTLE_REVIEWED_SEEDS = (
    "face:0006:497376d96c",
    "face:0013:3dd5b583f5",
    "face:0014:d1641b8e0f",
    "face:0016:598a8b2096",
    "face:0017:5149e3a84c",
    "face:0018:c63e0bcf7d",
    "face:0019:1472ef2113",
    "face:0022:81651f3ec3",
    "face:0023:20a942b90b",
    "face:0024:31ee2c53b9",
    "face:0025:ea457de890",
    "face:0026:d1661c77d4",
    "face:0027:f71e4a6507",
    "face:0028:ccfc0d2305",
    "face:0030:4a1f39a4e5",
    "face:0033:592d8d4000",
    "face:0036:defbff2c31",
    "face:0037:feb021de95",
    "face:0038:ff2fe30a50",
)
WHISTLE_RELATION_TARGETS = (
    "face:0024:31ee2c53b9",
    "face:0028:ccfc0d2305",
)


class FinishAnchorCompletionTests(unittest.TestCase):
    def test_whistle_anchor_inventory_includes_exterior_r10_and_excludes_internal_r14(
        self,
    ) -> None:
        shape = cq.importers.importStep(str(WHISTLE_SOURCE)).val()
        assert isinstance(shape, cq.Shape)

        anchors = find_exterior_cylindrical_finish_anchors(
            shape,
            relation_target_handles=WHISTLE_RELATION_TARGETS,
        )
        handles = {anchor.handle for anchor in anchors}
        kinds = {anchor.handle: anchor.transition_kind for anchor in anchors}

        self.assertIn("face:0008:b3f1ebe6f3", handles)
        self.assertNotIn("face:0007:935dd17c49", handles)
        self.assertEqual(kinds["face:0008:b3f1ebe6f3"], "corner_sharpen")
        self.assertEqual(kinds["face:0024:31ee2c53b9"], "relation_required")
        self.assertEqual(kinds["face:0028:ccfc0d2305"], "relation_required")

    def test_remove_finish_selection_completion_adds_only_the_omitted_r10_anchor(
        self,
    ) -> None:
        shape = cq.importers.importStep(str(WHISTLE_SOURCE)).val()
        assert isinstance(shape, cq.Shape)

        selection = expand_edge_finish_targets(
            shape,
            WHISTLE_REVIEWED_SEEDS,
            {
                "finish_kind": "mixed",
                "group_policy": "exact",
                "source_completion_mode": "exterior_cylindrical_finish_anchors",
                "reference_rail_relations": [
                    {
                        "target_face_handle": "face:0024:31ee2c53b9",
                        "reference_support_handle": "face:0021:e2fb2da607",
                    },
                    {
                        "target_face_handle": "face:0028:ccfc0d2305",
                        "reference_support_handle": "face:0002:c005e488d6",
                    },
                ],
            },
        )

        self.assertEqual(selection.seed_handles, WHISTLE_REVIEWED_SEEDS)
        self.assertEqual(selection.completion_added_handles, ("face:0008:b3f1ebe6f3",))
        self.assertEqual(len(selection.handles), 20)
        self.assertIn("face:0008:b3f1ebe6f3", selection.handles)
        self.assertNotIn("face:0007:935dd17c49", selection.handles)


if __name__ == "__main__":
    unittest.main()
