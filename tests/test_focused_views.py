"""Contract tests for deterministic target-focused source views."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad.models import (
    CandidateTargetGroup,
    EditTask,
    Operation,
)
from src.harnesses.neuralcad.observer import inspect_step


class FocusedViewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-focus-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "source.step"
        shape = cast(cq.Shape, cq.Workplane("XY").box(30, 20, 10).val())
        cq.exporters.export(shape, str(self.step_path))
        self.task = EditTask(
            request_id="focused-box",
            instruction="Round the front edge.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)
        self.target = next(
            feature for feature in self.snapshot.features if feature.kind == "edge"
        )
        self.group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=self.snapshot.source_sha256,
            member_kind="edge",
            member_handles=(self.target.handle,),
            marker_handles=(self.target.handle,),
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="The requested front edge.",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_returns_redacted_enlarged_focus_boards_with_context(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            (self.group,),
            self.root / "focused",
            max_views=2,
        )

        self.assertEqual(packet.request_id, self.task.request_id)
        self.assertEqual(packet.source_sha256, self.snapshot.source_sha256)
        self.assertEqual(len(packet.views), 2)
        self.assertTrue(all(view.group_ids == ("TG01",) for view in packet.views))
        self.assertTrue(all(Path(view.image_path).is_file() for view in packet.views))
        self.assertTrue(all(view.image_sha256 for view in packet.views))
        self.assertTrue(
            all(
                view.crop_bounds.width_px < 512 and view.crop_bounds.height_px < 512
                for view in packet.views
            )
        )
        self.assertTrue(
            all(
                any(marker.visible_in_crop for marker in view.marker_visibility)
                for view in packet.views
            )
        )
        with Image.open(packet.views[0].image_path) as board:
            self.assertGreater(
                board.width,
                packet.views[0].context_inset_bounds.width_px,
            )
            self.assertGreater(
                board.height,
                packet.views[0].context_inset_bounds.height_px,
            )
        self.assertNotIn(self.target.handle, packet.model_dump_json())

    def test_keeps_a_local_crop_when_group_markers_span_the_parent(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        edges = tuple(
            feature.handle
            for feature in self.snapshot.features
            if feature.kind == "edge"
        )
        group = self.group.model_copy(
            update={"member_handles": edges, "marker_handles": edges}
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            (group,),
            self.root / "all-edge-focus",
            max_views=1,
        )

        record = packet.views[0]
        self.assertLessEqual(record.crop_bounds.width_px, 384)
        self.assertLessEqual(record.crop_bounds.height_px, 384)
        self.assertTrue(
            any(marker.visible_in_crop for marker in record.marker_visibility)
        )

    def test_uses_declared_markers_when_group_has_more_than_fourteen_members(
        self,
    ) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        source = self.root / "many-edges.step"
        solids = [
            cast(
                cq.Shape, cq.Workplane("XY").box(10, 10, 10).translate((x, 0, 0)).val()
            )
            for x in (-20, 0, 20)
        ]
        cq.exporters.export(cq.Compound.makeCompound(solids), str(source))
        task = self.task.model_copy(update={"step_path": source})
        snapshot = inspect_step(task)
        edges = tuple(
            feature.handle for feature in snapshot.features if feature.kind == "edge"
        )
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=snapshot.source_sha256,
            member_kind="edge",
            member_handles=edges,
            marker_handles=edges[:2],
            compatible_operations=(Operation.FILLET_EDGES,),
            semantic_summary="A large all-edge group with two focus markers.",
        )

        packet = build_focused_view_packet(
            task,
            snapshot,
            (group,),
            self.root / "marker-budget-focus",
            max_views=1,
        )

        self.assertEqual(len(packet.views[0].marker_visibility), 2)
        self.assertNotIn(edges[2], packet.model_dump_json())

    def test_uses_target_geometry_instead_of_world_front_camera_name(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            (self.group,),
            self.root / "orientation-neutral-focus",
            max_views=1,
        )

        self.assertTrue(packet.views[0].parent_camera.startswith("target_"))
        self.assertTrue(
            any(
                marker.visible_in_parent for marker in packet.views[0].marker_visibility
            )
        )

    def test_relational_focus_compares_target_and_reference_sides(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        edges = [
            feature for feature in self.snapshot.features if feature.kind == "edge"
        ]
        target = max(edges, key=lambda feature: feature.center_xyz_mm[0])
        reference = min(edges, key=lambda feature: feature.center_xyz_mm[0])
        group = self.group.model_copy(
            update={
                "member_handles": (target.handle,),
                "marker_handles": (target.handle,),
                "reference_handles": (reference.handle,),
                "reference_marker_handles": (reference.handle,),
                "source_evidence": {
                    "query": "opposite_side_correspondence",
                    "relation_axis": "X",
                    "relation_plane": "YZ",
                    "target_side": "positive",
                    "reference_side": "negative",
                },
            }
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            (group,),
            self.root / "relational-focus",
            max_views=3,
        )

        self.assertEqual(
            {view.parent_camera for view in packet.views},
            {
                "relation_target_side",
                "relation_reference_side",
                "relation_oblique",
            },
        )
        roles = {
            role
            for view in packet.views
            for marker in view.marker_visibility
            for role in marker.roles
        }
        self.assertEqual(roles, {"target", "reference"})
        self.assertNotIn(target.handle, packet.model_dump_json())
        self.assertNotIn(reference.handle, packet.model_dump_json())

    def test_three_candidate_boards_each_show_their_own_group(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        faces = [
            feature
            for feature in self.snapshot.features
            if feature.kind == "face" and feature.geometry_type == "PLANE"
        ][:3]
        context = next(
            feature for feature in self.snapshot.features if feature.kind == "solid"
        )
        groups = tuple(
            CandidateTargetGroup(
                group_id=f"TG{index:02d}",
                source_sha256=self.snapshot.source_sha256,
                member_kind="face",
                member_handles=(face.handle,),
                marker_handles=(face.handle,),
                context_handles=(context.handle,),
                context_marker_handles=(context.handle,),
                compatible_operations=(Operation.OFFSET_FACE,),
                semantic_summary=f"Candidate planar region {index}.",
            )
            for index, face in enumerate(faces, start=1)
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            groups,
            self.root / "three-candidate-focus",
            max_views=3,
        )

        self.assertEqual(
            {view.group_ids for view in packet.views},
            {("TG01",), ("TG02",), ("TG03",)},
        )
        for view in packet.views:
            self.assertTrue(
                any(
                    marker.visible_in_crop
                    and "target" in marker.roles
                    and set(marker.group_ids).intersection(view.group_ids)
                    for marker in view.marker_visibility
                )
            )

    def test_competing_relations_get_own_transverse_comparison_cameras(self) -> None:
        from src.harnesses.neuralcad.focused_views import target_camera_set

        edges = [
            feature for feature in self.snapshot.features if feature.kind == "edge"
        ]
        x_target = max(edges, key=lambda feature: feature.center_xyz_mm[0])
        x_reference = min(edges, key=lambda feature: feature.center_xyz_mm[0])
        y_target = max(edges, key=lambda feature: feature.center_xyz_mm[1])
        y_reference = min(edges, key=lambda feature: feature.center_xyz_mm[1])
        groups = (
            self.group.model_copy(
                update={
                    "member_handles": (x_target.handle,),
                    "marker_handles": (x_target.handle,),
                    "reference_handles": (x_reference.handle,),
                    "reference_marker_handles": (x_reference.handle,),
                    "source_evidence": {
                        "relation_axis": "X",
                        "target_side": "positive",
                    },
                }
            ),
            self.group.model_copy(
                update={
                    "group_id": "TG02",
                    "member_handles": (y_target.handle,),
                    "marker_handles": (y_target.handle,),
                    "reference_handles": (y_reference.handle,),
                    "reference_marker_handles": (y_reference.handle,),
                    "source_evidence": {
                        "relation_axis": "Y",
                        "target_side": "positive",
                    },
                }
            ),
        )

        cameras = target_camera_set(self.task, groups)

        for index, relation_axis in enumerate(((1, 0, 0), (0, 1, 0)), start=1):
            own = [
                camera
                for camera in cameras
                if camera.name.startswith(f"candidate_{index:02d}_relation_oblique_")
            ]
            self.assertEqual(len(own), 2)
            for camera in own:
                self.assertAlmostEqual(
                    sum(
                        component * axis_component
                        for component, axis_component in zip(
                            camera.eye_offset_direction_xyz,
                            relation_axis,
                            strict=True,
                        )
                    ),
                    0.0,
                    places=6,
                )

    def test_cylindrical_finish_camera_shows_its_visible_surface(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        source = self.root / "cylinder.step"
        shape = cast(cq.Shape, cq.Workplane("XZ").circle(10).extrude(4).val())
        cq.exporters.export(shape, str(source))
        task = self.task.model_copy(
            update={
                "step_path": source,
                "instruction": "Replace the front-center cylindrical fillet.",
            }
        )
        snapshot = inspect_step(task)
        target = next(
            feature
            for feature in snapshot.features
            if feature.kind == "face" and feature.geometry_type == "CYLINDER"
        )
        group = CandidateTargetGroup(
            group_id="TG01",
            source_sha256=snapshot.source_sha256,
            member_kind="face",
            member_handles=(target.handle,),
            marker_handles=(target.handle,),
            compatible_operations=(Operation.REMOVE_EDGE_FINISH,),
            semantic_summary="One cylindrical finish candidate.",
        )

        packet = build_focused_view_packet(
            task,
            snapshot,
            (group,),
            self.root / "axis-aligned-finish",
            max_views=1,
        )

        self.assertTrue(packet.views[0].parent_camera.startswith("target_oblique_"))
        self.assertTrue(packet.views[0].marker_visibility[0].visible_in_parent)

    def test_refuses_stale_unknown_empty_reused_and_over_budget_requests(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        stale = self.group.model_copy(update={"source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "stale source"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (stale,),
                self.root / "stale",
            )

        unknown = self.group.model_copy(
            update={"member_handles": ("edge:not-in-snapshot",), "marker_handles": ()}
        )
        with self.assertRaisesRegex(ValueError, "unknown members"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (unknown,),
                self.root / "unknown",
            )

        unknown_marker = self.group.model_copy(
            update={"marker_handles": ("edge:not-in-snapshot",)}
        )
        with self.assertRaisesRegex(ValueError, "unknown focus markers"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (unknown_marker,),
                self.root / "unknown-marker",
            )

        empty = self.group.model_copy(
            update={"member_handles": (), "marker_handles": ()}
        )
        with self.assertRaisesRegex(ValueError, "is empty"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (empty,),
                self.root / "empty",
            )

        reused = self.root / "reused"
        reused.mkdir()
        with self.assertRaisesRegex(FileExistsError, "must be new"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (self.group,),
                reused,
            )

        with self.assertRaisesRegex(ValueError, "max_views must be between"):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (self.group,),
                self.root / "over-budget",
                max_views=4,
            )

    def test_refuses_a_source_that_changes_during_rendering(self) -> None:
        from src.harnesses.neuralcad.focused_views import (
            build_focused_view_packet,
            build_grounded_view_packet as real_build_grounded_view_packet,
        )

        def render_then_mutate(*args, **kwargs):
            packet = real_build_grounded_view_packet(*args, **kwargs)
            self.step_path.write_bytes(self.step_path.read_bytes() + b"\n")
            return packet

        with (
            patch(
                "src.harnesses.neuralcad.focused_views.build_grounded_view_packet",
                side_effect=render_then_mutate,
            ),
            self.assertRaisesRegex(ValueError, "changed during"),
        ):
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (self.group,),
                self.root / "mutated-during-render",
            )


class FocusedViewPruningTests(unittest.TestCase):
    """One ungroundable group must not take the visible candidates down with it.

    The fixture wraps a small core solid completely inside a shell solid, so the
    core's faces are occluded from every direction by construction.  That is a
    real geometric ungroundable target, not a stubbed renderer.
    """

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="neuralcad-prune-")
        self.root = Path(self.temporary.name)
        self.step_path = self.root / "shell.step"
        shell = cast(cq.Shape, cq.Workplane("XY").box(40, 30, 20).val())
        core = cast(cq.Shape, cq.Workplane("XY").box(8, 6, 4).val())
        cq.exporters.export(
            cq.Compound.makeCompound([shell, core]),
            str(self.step_path),
        )
        self.task = EditTask(
            request_id="pruned-focus",
            instruction="Offset the selected panel outward.",
            step_path=self.step_path,
        )
        self.snapshot = inspect_step(self.task)
        solids = [
            feature for feature in self.snapshot.features if feature.kind == "solid"
        ]
        self.assertEqual(len(solids), 2)
        core_solid = min(solids, key=lambda feature: feature.volume_mm3 or 0.0)
        shell_solid = max(solids, key=lambda feature: feature.volume_mm3 or 0.0)
        faces = [
            feature for feature in self.snapshot.features if feature.kind == "face"
        ]
        self.hidden_faces = [
            feature
            for feature in faces
            if core_solid.handle in feature.owner_solid_handles
        ]
        self.visible_faces = [
            feature
            for feature in faces
            if shell_solid.handle in feature.owner_solid_handles
        ]
        self.assertGreaterEqual(len(self.hidden_faces), 2)
        self.assertGreaterEqual(len(self.visible_faces), 2)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _group(self, group_id: str, face) -> CandidateTargetGroup:
        return CandidateTargetGroup(
            group_id=group_id,
            source_sha256=self.snapshot.source_sha256,
            member_kind="face",
            member_handles=(face.handle,),
            marker_handles=(face.handle,),
            compatible_operations=(Operation.OFFSET_FACE,),
            semantic_summary=f"Candidate planar region {group_id}.",
        )

    def test_prunes_the_ungroundable_group_and_keeps_the_visible_boards(self) -> None:
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        groups = (
            self._group("TG01", self.visible_faces[0]),
            self._group("TG02", self.hidden_faces[0]),
            self._group("TG03", self.visible_faces[1]),
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            groups,
            self.root / "pruned",
            max_views=3,
        )

        self.assertEqual(packet.group_ids, ("TG01", "TG02", "TG03"))
        self.assertEqual(
            [view.group_ids for view in packet.views],
            [("TG01",), ("TG03",)],
        )
        self.assertEqual(
            [pruned.group_id for pruned in packet.pruned_groups],
            ["TG02"],
        )
        pruned = packet.pruned_groups[0]
        self.assertEqual(pruned.reason_code, "no_visible_focus_marker")
        self.assertIn("visible focus marker", pruned.reason)
        self.assertGreater(pruned.inspected_view_count, 0)
        recorded = json.loads((self.root / "pruned" / "packet.json").read_text())
        self.assertEqual(
            [item["group_id"] for item in recorded["pruned_groups"]],
            ["TG02"],
        )

    def test_pruning_keeps_each_survivor_on_its_own_candidate_camera(self) -> None:
        """Survivors keep their original batch position, and their own cameras.

        ``candidate_NN_`` cameras are named from a group's index in the batch and
        exist only in the target camera set, so this pins two things at once: a
        prune does not renumber the groups after it, and the extra canonical
        render a prune triggers does not displace a board that already ranked.
        """

        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        groups = (
            self._group("TG01", self.visible_faces[0]),
            self._group("TG02", self.hidden_faces[0]),
            self._group("TG03", self.visible_faces[1]),
        )

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            groups,
            self.root / "camera-index",
            max_views=3,
        )

        cameras = {view.group_ids[0]: view.parent_camera for view in packet.views}
        self.assertTrue(cameras["TG01"].startswith("candidate_01_"))
        self.assertTrue(cameras["TG03"].startswith("candidate_03_"))

    def test_pruning_only_happens_after_a_second_look(self) -> None:
        """A group is dropped only once the canonical cameras also fail it.

        The prune triggers an extra canonical render, so the recorded reason must
        account for both camera sets: seven target views plus seven canonical
        ones.  Anything less would drop a candidate the harness never fully
        looked for.
        """

        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        groups = (
            self._group("TG01", self.visible_faces[0]),
            self._group("TG02", self.hidden_faces[0]),
            self._group("TG03", self.visible_faces[1]),
        )
        output = self.root / "second-look"

        packet = build_focused_view_packet(
            self.task,
            self.snapshot,
            groups,
            output,
            max_views=3,
        )

        self.assertTrue((output / "canonical_fallback").is_dir())
        self.assertEqual(len(packet.pruned_groups), 1)
        self.assertEqual(packet.pruned_groups[0].inspected_view_count, 14)

    def test_every_group_ungroundable_names_the_groups_it_could_not_show(
        self,
    ) -> None:
        from src.harnesses.neuralcad.active_perception import FocusGroundingError
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        groups = (
            self._group("TG01", self.hidden_faces[0]),
            self._group("TG02", self.hidden_faces[1]),
        )

        with self.assertRaises(FocusGroundingError) as raised:
            build_focused_view_packet(
                self.task,
                self.snapshot,
                groups,
                self.root / "all-hidden",
                max_views=3,
            )

        self.assertIsInstance(raised.exception, ValueError)
        self.assertEqual(raised.exception.group_ids, ("TG01", "TG02"))
        message = str(raised.exception)
        self.assertIn("TG01", message)
        self.assertIn("TG02", message)
        self.assertIn("visible focus marker", message)

    def test_a_single_ungroundable_group_names_itself(self) -> None:
        from src.harnesses.neuralcad.active_perception import FocusGroundingError
        from src.harnesses.neuralcad.focused_views import build_focused_view_packet

        with self.assertRaises(FocusGroundingError) as raised:
            build_focused_view_packet(
                self.task,
                self.snapshot,
                (self._group("TG01", self.hidden_faces[0]),),
                self.root / "single-hidden",
                max_views=2,
            )

        self.assertEqual(raised.exception.group_ids, ("TG01",))
        self.assertIn("TG01", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
