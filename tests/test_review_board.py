"""Tests for the Public-48 human review board and its verifier."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.public48 import changed_region as cr
from experiments.public48 import refresh_argus5_board as refresh
from experiments.public48 import review_board
from experiments.public48 import review_history as rh
from experiments.public48.review_board import CardVisuals, ChangeSummary
from experiments.public48.verify_review_board import markup_faults, verify_board

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "experiments/public48/artifacts/full48_reviewed_v1"
BREPS = ROOT / "data/edit_192_external/breps"
# Request #13 "Heatbreak lower chamfer": the measured motivating case.  The
# human edit removes 0.4255 mm3 (0.0013%) from a 33 916.710 mm3 part whose
# bounding-box diagonal is 138.762 mm, so one metric voxel is 1.084 mm.
CHAMFER_SOURCE = BREPS / "B7A2N74ZJBF9MZHU_1770169581.2959814.step"
CHAMFER_REFERENCE = BREPS / "B7A2N74ZJBF9MZHU_1770169670.772366.step"
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63f8ffff3f0005fe02fea735c8710000000049454e44ae426082"
)

REQUEST_ONE = "3YH2WFSRM22W7DKT_1769773134.1453462"
REQUEST_TWO = "B7A2N74ZJBF9MZHU_1770166308.11235"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _write_png(path: Path, payload: bytes = PNG_BYTES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _synthetic_run(root: Path) -> Path:
    """Two cases in reverse directory order so ledger ordering is observable."""

    run_dir = root / "run"
    _write_json(
        run_dir / "summary.json",
        {
            "condition": "synthetic",
            "model_calls": {"count": 4, "input_tokens": 1000, "output_tokens": 200},
        },
    )
    second = run_dir / "cases" / "04-B7A2N74ZJBF9MZHU-1770166308-11235"
    _write_json(
        second / "case_summary.json",
        {
            "index": 4,
            "request_id": REQUEST_TWO,
            "title": "Spanner cutout depth",
            "instruction": 'Make the cutout shallower & keep "size" <b>the same</b>.',
            "batch": "A",
            "difficulty": "easy",
            "status": "executed",
            "selected_route": "passthrough",
            "selection_rule": "visual_verdict",
            "candidate_disposition": "source_fallback",
            "model_calls": {"count": 2, "input_tokens": 400, "output_tokens": 80},
            "route_trials": [
                {
                    "route": "passthrough",
                    "status": "produced",
                    "disposition": "source_fallback",
                    "verdict": "absent",
                    "visual_evidence": "Passthrough is the unchanged source.",
                    "source_similarity": 1.0,
                },
                {
                    "route": "script",
                    "status": "empty",
                    "disposition": "none",
                    "verdict": "unknown",
                    "failure_stage": "execution",
                },
            ],
        },
    )
    first = run_dir / "cases" / "01-3YH2WFSRM22W7DKT-1769773134-1453462"
    _write_json(
        first / "case_summary.json",
        {
            "index": 1,
            "request_id": REQUEST_ONE,
            "title": "Red-platform relief holes",
            "instruction": "Add bigger amount of cylindrical holes into the platforms.",
            "batch": "A",
            "difficulty": "easy",
            "status": "executed",
            "selected_route": "script",
            "selection_rule": "visual_verdict",
            "candidate_disposition": "best_effort",
            "model_calls": {"count": 2, "input_tokens": 600, "output_tokens": 120},
            "route_trials": [
                {
                    "route": "script",
                    "status": "produced",
                    "disposition": "best_effort",
                    "verdict": "applied",
                    "visual_evidence": "The candidate adds a grid of holes.",
                    "source_similarity": 0.89,
                }
            ],
        },
    )
    _write_json(
        first / "run_01" / "portfolio.json",
        {
            "deciding_rule": "visual_verdict",
            "selected_route": "script",
            "ranking": [
                {
                    "route": "script",
                    "rank": 1,
                    "retained": True,
                    "winner": True,
                    "winner_decided_by": "visual_verdict",
                }
            ],
            "trials": [
                {
                    "route": "script",
                    "status": "produced",
                    "input_tokens": 600,
                    "output_tokens": 120,
                    "duration_ms": 2000,
                }
            ],
        },
    )
    return run_dir


def _synthetic_callout(kind: cr.ComparisonKind) -> cr.ChangeCallout:
    """A callout with request #13's measured numbers, no geometry needed."""

    source = cr.ShapeFacts(
        path="source.step",
        volume_mm3=33916.7102,
        solid_count=9,
        face_count=1278,
        bbox_min_mm=(-57.0, -64.041, -6.0),
        bbox_max_mm=(56.0, 8.0, 30.0),
        diagonal_mm=138.762,
    )
    other = cr.ShapeFacts(
        path="other.step",
        volume_mm3=33916.2847,
        solid_count=9,
        face_count=1279,
        bbox_min_mm=(-57.0, -64.041, -6.0),
        bbox_max_mm=(56.0, 8.0, 30.0),
        diagonal_mm=138.762,
    )
    voxel_mm, basis = cr.metric_voxel(source, other)
    region = cr.RegionDiff(
        changed=True,
        metric_threshold_mm=1.5 * voxel_mm,
        metric_changed_points=0,
        metric_sample_points=40000,
        detection_threshold_mm=0.1016,
        ladder_steps=4,
        ladder_floor_mm=0.04,
        region_sample_points=990972,
        changed_points=262,
        clusters_kept=1,
        clusters_dropped=0,
        bbox_min_mm=(-3.45, -43.449, 7.5),
        bbox_max_mm=(3.45, -36.551, 7.556),
        centroid_mm=(-0.042, -39.953, 7.501),
        note="Found only at 0.1016 mm",
    )
    return cr.build_callout(
        kind, source, other, region, voxel_mm=voxel_mm, voxel_basis=basis
    )


def _synthetic_zoom(kind: cr.ComparisonKind, *, matched: bool = True) -> cr.ZoomPair:
    return cr.ZoomPair(
        kind=kind,
        produced=True,
        reason="cropped from a 3072 px matched pair at camera toprightiso",
        camera_name="toprightiso",
        matched=matched,
        source_orientation_sha256="c" * 64,
        other_orientation_sha256="c" * 64 if matched else "d" * 64,
        source_projection_sha256="e" * 64,
        other_projection_sha256="e" * 64,
        render_px=3072,
        crop_px=(1402, 1603, 446, 446),
        magnification=6.89,
        pixel_difference=0.0077,
        cameras_tried=("toprightiso",),
        box_min_mm=(-6.2, -46.2, 4.7),
        box_max_mm=(6.2, -33.8, 10.3),
    )


def _fake_renderer(with_reference: bool = False):
    def render(record, board_dir, work_dir, reference_step):  # type: ignore[no-untyped-def]
        asset_dir = board_dir / "assets" / f"{record.index:02d}-case"
        _write_png(asset_dir / "context.png")
        _write_png(asset_dir / "pair_source.png", PNG_BYTES + b"\n")
        _write_png(asset_dir / "pair_candidate.png", PNG_BYTES + b"\n\n")
        _write_png(asset_dir / "zoom_source.png", PNG_BYTES + b"z")
        _write_png(asset_dir / "zoom_candidate.png", PNG_BYTES + b"zz")
        visuals = CardVisuals(
            context_image=f"assets/{record.index:02d}-case/context.png",
            context_policy="synthetic context",
            pair_source=f"assets/{record.index:02d}-case/pair_source.png",
            pair_candidate=f"assets/{record.index:02d}-case/pair_candidate.png",
            camera_name="target_oblique_u_plus",
            camera_provenance="geometry_diff",
            camera_policy="synthetic policy",
            cameras_match=True,
            orientation_sha256="a" * 64,
            projection_sha256="b" * 64,
            pixel_difference=0.4,
            change_visible=True,
            cameras_tried=("target_oblique_u_plus",),
            change=ChangeSummary(
                changed=True,
                threshold_mm=0.5,
                source_points=100,
                candidate_points=140,
                removed_points=0,
                added_points=40,
                bbox_min_mm=(0.0, 0.0, 0.0),
                bbox_max_mm=(1.0, 2.0, 3.0),
                centroid_mm=(0.5, 1.0, 1.5),
            ),
            candidate_callout=_synthetic_callout("candidate"),
            candidate_zoom=_synthetic_zoom("candidate"),
            zoom_source=f"assets/{record.index:02d}-case/zoom_source.png",
            zoom_candidate=f"assets/{record.index:02d}-case/zoom_candidate.png",
        )
        if with_reference:
            _write_png(asset_dir / "reference_source.png", PNG_BYTES + b"\n\n\n")
            _write_png(asset_dir / "reference.png", PNG_BYTES + b"\n\n\n\n")
            visuals.reference_source = (
                f"assets/{record.index:02d}-case/reference_source.png"
            )
            visuals.reference_image = f"assets/{record.index:02d}-case/reference.png"
            visuals.reference_camera_note = "synthetic reference pair"
        return visuals

    return render


class ReviewBoardAssemblyTest(unittest.TestCase):
    """The board is built from run artifacts alone and passes its own verifier."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-board-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_board_orders_cards_and_places_request_before_visuals(self) -> None:
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer()
        )
        self.assertEqual([card["index"] for card in payload["cards"]], [1, 4])

        document = (self.board / "index.html").read_text(encoding="utf-8")
        for card in payload["cards"]:
            escaped = (
                card["instruction"]
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
                .replace("'", "&#x27;")
            )
            self.assertIn(escaped, document)
            request_at = document.index(escaped)
            image_at = document.index(
                card["images"]["pair_source"], request_at - len(document)
            )
            self.assertLess(
                request_at,
                image_at,
                "the verbatim request must precede the card's visuals",
            )
        self.assertNotIn("post-hoc human reference", document.lower())
        self.assertNotIn("<script src", document.lower())
        self.assertNotIn("<link", document.lower())
        self.assertNotIn("http://", document)

    def test_header_reports_route_verdict_and_camera_counts(self) -> None:
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer()
        )
        totals = payload["totals"]
        self.assertEqual(totals["cards"], 2)
        self.assertEqual(
            totals["winning_route_counts"], {"script": 1, "passthrough": 1}
        )
        self.assertEqual(totals["visual_verdict_counts"], {"applied": 1, "absent": 1})
        self.assertEqual(totals["camera_provenance_counts"], {"geometry_diff": 2})
        self.assertIsNone(totals["model_cost_usd"])
        self.assertEqual(totals["model_tokens"]["input_tokens"], 1000)
        self.assertEqual(totals["cameras_mismatched"], 0)

    def test_verifier_accepts_a_freshly_built_board(self) -> None:
        review_board.build_board(self.run_dir, self.board, renderer=_fake_renderer())
        report = verify_board(self.board)
        self.assertTrue(report["ok"])
        self.assertEqual(report["cards"], 2)
        self.assertEqual(report["matched_pairs"], 2)
        self.assertFalse(report["with_reference"])

    def test_verifier_rejects_a_tampered_asset(self) -> None:
        review_board.build_board(self.run_dir, self.board, renderer=_fake_renderer())
        target = self.board / "assets" / "01-case" / "pair_candidate.png"
        target.write_bytes(target.read_bytes() + b"tampered")
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("sha256 mismatch", str(caught.exception))

    def test_verifier_rejects_a_missing_asset(self) -> None:
        review_board.build_board(self.run_dir, self.board, renderer=_fake_renderer())
        (self.board / "assets" / "01-case" / "context.png").unlink()
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("does not exist", str(caught.exception))

    def test_verifier_rejects_a_mismatched_camera_pair(self) -> None:
        def broken(record, board_dir, work_dir, reference_step):  # type: ignore[no-untyped-def]
            visuals = _fake_renderer()(record, board_dir, work_dir, reference_step)
            visuals.cameras_match = False
            return visuals

        review_board.build_board(self.run_dir, self.board, renderer=broken)
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("do not share a camera matrix", str(caught.exception))

    def test_verifier_rejects_hidden_ground_truth(self) -> None:
        review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(with_reference=True)
        )
        summary = json.loads((self.board / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["with_reference"])
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("without --with-reference", str(caught.exception))

    def test_reference_row_is_labelled_post_hoc_when_enabled(self) -> None:
        review_board.build_board(
            self.run_dir,
            self.board,
            with_reference=True,
            renderer=_fake_renderer(with_reference=True),
        )
        report = verify_board(self.board)
        self.assertTrue(report["with_reference"])
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("Post-hoc human reference", document)

    def test_marker_budget_is_recorded_and_within_the_cap(self) -> None:
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer()
        )
        self.assertEqual(payload["max_markers_per_image"], 3)
        for card in payload["cards"]:
            self.assertTrue(card["markers_drawn"])
            for count in card["markers_drawn"].values():
                self.assertLessEqual(count, 3)

    def test_render_failures_become_board_evidence(self) -> None:
        def failing(record, board_dir, work_dir, reference_step):  # type: ignore[no-untyped-def]
            raise RuntimeError("Aspect_DisplayConnectionDefinitionError")

        payload = review_board.build_board(self.run_dir, self.board, renderer=failing)
        self.assertEqual(len(payload["render_errors"]), 2)
        self.assertEqual(
            payload["totals"]["camera_provenance_counts"], {"render_failed": 2}
        )
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("Aspect_DisplayConnectionDefinitionError", document)


class MarkupAuditTest(unittest.TestCase):
    """The board's own verifier rejects malformed markup."""

    def test_balanced_markup_has_no_faults(self) -> None:
        self.assertEqual(markup_faults("<div><p>ok</p><img src='a.png'></div>"), [])

    def test_unclosed_and_crossed_tags_are_reported(self) -> None:
        self.assertTrue(markup_faults("<div><section>text</div></section>"))
        self.assertTrue(markup_faults("<div><span>text</span>"))

    def test_verifier_rejects_a_broken_page(self) -> None:
        with tempfile.TemporaryDirectory(prefix="review-board-markup-") as temporary:
            root = Path(temporary)
            run_dir = _synthetic_run(root)
            board = root / "board"
            payload = review_board.build_board(
                run_dir, board, renderer=_fake_renderer()
            )
            index = board / "index.html"
            index.write_text(
                index.read_text(encoding="utf-8") + "</section>", encoding="utf-8"
            )
            payload["index_html_sha256"] = hashlib.sha256(
                index.read_bytes()
            ).hexdigest()
            (board / "summary.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaises(AssertionError) as caught:
                verify_board(board)
            self.assertIn("markup is not well formed", str(caught.exception))


class IncompleteRunTest(unittest.TestCase):
    """A case that has not finished still gets a card with its request text."""

    def test_missing_case_summary_falls_back_to_the_status_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="review-board-partial-") as temporary:
            root = Path(temporary)
            run_dir = root / "run"
            case_dir = run_dir / "cases" / "01-3YH2WFSRM22W7DKT-1769773134-1453462"
            (case_dir / "run_01").mkdir(parents=True, exist_ok=True)
            records = review_board.collect_cases(run_dir)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record.index, 1)
            self.assertEqual(record.request_id, REQUEST_ONE)
            self.assertEqual(record.status, "incomplete")
            self.assertIn("cylindrical holes", record.instruction)
            self.assertTrue(record.notes)


@unittest.skipUnless(ARTIFACTS.is_dir(), "Public-48 portfolio artifacts are absent")
class RealRunCollectionTest(unittest.TestCase):
    """Collection over the recorded portfolio run, without any rendering."""

    def test_cases_are_ordered_and_carry_decision_evidence(self) -> None:
        records = review_board.collect_cases(ARTIFACTS)
        self.assertEqual(
            [record.index for record in records],
            sorted(record.index for record in records),
        )
        first = records[0]
        self.assertEqual(first.winning_route, "script")
        self.assertEqual(first.verdict, "applied")
        self.assertIsNotNone(first.evidence)
        self.assertIsNotNone(first.source_similarity)
        self.assertEqual(
            [trial.route for trial in first.trials],
            ["typed_focused", "typed_direct", "script", "passthrough"],
        )
        failed = next(trial for trial in first.trials if trial.route == "typed_focused")
        self.assertEqual(failed.status, "empty")
        self.assertEqual(failed.failure_stage, "planner")
        self.assertIsNotNone(failed.error)

    def test_known_target_case_exposes_executed_handles(self) -> None:
        records = {
            record.index: record for record in review_board.collect_cases(ARTIFACTS)
        }
        known = records[2]
        self.assertEqual(known.winning_route, "typed_direct")
        self.assertTrue(known.executed_target_handles)
        self.assertTrue(
            all(handle.startswith("face:") for handle in known.executed_target_handles)
        )


@unittest.skipUnless(ARTIFACTS.is_dir(), "Public-48 portfolio artifacts are absent")
class GeometryDiffTest(unittest.TestCase):
    """The changed-region diff is measured from geometry, not from the request."""

    def test_diff_finds_added_material_and_reports_none_for_passthrough(self) -> None:
        records = {
            record.index: record for record in review_board.collect_cases(ARTIFACTS)
        }
        edited = records[1]
        assert edited.source_step is not None and edited.candidate_step is not None
        change = review_board.geometry_change(edited.source_step, edited.candidate_step)
        self.assertTrue(change.changed)
        self.assertGreater(change.added_points, 0)
        self.assertIsNotNone(change.bbox_min_mm)

        unchanged = records[4]
        assert unchanged.source_step is not None
        self.assertEqual(
            review_board.geometry_change(
                unchanged.source_step, unchanged.source_step
            ).changed,
            False,
        )


@unittest.skipUnless(ARTIFACTS.is_dir(), "Public-48 portfolio artifacts are absent")
@unittest.skipUnless(os.environ.get("DISPLAY"), "OCP rendering needs an X display")
class RenderedBoardTest(unittest.TestCase):
    """One real case rendered end to end, including the shared-camera invariant."""

    def test_single_case_board_shares_camera_matrices(self) -> None:
        with tempfile.TemporaryDirectory(prefix="review-board-render-") as temporary:
            board = Path(temporary) / "board"
            payload = review_board.build_board(ARTIFACTS, board, only_index=(1,))
            self.assertEqual(payload["totals"]["cards"], 1)
            card = payload["cards"][0]
            self.assertEqual(card["camera"]["provenance"], "geometry_diff")
            self.assertTrue(card["camera"]["matched"])
            self.assertEqual(
                card["camera"]["orientation_sha256"],
                card["camera"]["orientation_sha256"],
            )
            self.assertIn("pair_source", card["images"])
            self.assertIn("pair_candidate", card["images"])
            self.assertGreater(card["pixel_difference"], 0.0)
            report = verify_board(board)
            self.assertTrue(report["ok"])
            self.assertEqual(report["matched_pairs"], 1)

    def test_unchanged_candidate_renders_identical_pixels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="review-board-noop-") as temporary:
            board = Path(temporary) / "board"
            payload = review_board.build_board(ARTIFACTS, board, only_index=(4,))
            card = payload["cards"][0]
            self.assertEqual(card["camera"]["provenance"], "no_change")
            source = board / card["images"]["pair_source"]
            candidate = board / card["images"]["pair_candidate"]
            self.assertEqual(
                source.read_bytes(),
                candidate.read_bytes(),
                "one shared camera over identical geometry must give identical pixels",
            )
            document = (board / "index.html").read_text(encoding="utf-8")
            self.assertIn("No geometric change", document)


class ReviewerToolsTest(unittest.TestCase):
    """The reviewer's verdict tools are generated, not hand-injected."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-board-tools-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_generated_page_carries_verdicts_comments_and_storage_keys(self) -> None:
        review_board.build_board(self.run_dir, self.board, renderer=_fake_renderer())
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn('name="verdict-01"', document)
        self.assertIn('data-note="01"', document)
        self.assertIn('id="vb-dl"', document)
        self.assertIn('id="vb-export"', document)
        self.assertIn('var KEY="public48-verdicts-run", NKEY=KEY+"-notes"', document)
        self.assertIn("localStorage.setItem(KEY", document)
        self.assertIn("0 / 2 judged", document)
        self.assertTrue(verify_board(self.board)["ok"])

    def test_storage_key_follows_the_run_directory_name(self) -> None:
        """The live board's key must survive a regeneration unchanged."""

        self.assertEqual(
            review_board.verdict_storage_key(Path("/x/artifacts/final48_merged")),
            "public48-verdicts-final48_merged",
        )


class ZoomCalloutTest(unittest.TestCase):
    """Every card claims a changed-region callout and a verified zoom pair."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-board-zoom-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_zoom_pair_is_recorded_shown_and_verified(self) -> None:
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer()
        )
        for card in payload["cards"]:
            zoom = card["changed_region"]["candidate"]["zoom"]
            self.assertTrue(zoom["produced"])
            self.assertEqual(sorted(zoom["images"]), ["other", "source"])
            self.assertTrue(zoom["camera"]["matched"])
            self.assertEqual(
                zoom["camera"]["source_orientation_sha256"],
                zoom["camera"]["other_orientation_sha256"],
            )
            self.assertEqual(card["images"]["zoom_source"], zoom["images"]["source"])
        self.assertEqual(payload["totals"]["zoom_pairs"], 2)
        self.assertEqual(payload["totals"]["sub_voxel_changes"], 2)
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("below metric resolution", document)
        self.assertIn("zoomed to the changed region", document)
        report = verify_board(self.board)
        self.assertEqual(report["zoom_pairs"], 2)
        self.assertEqual(report["sub_voxel_changes"], 2)

    def test_verifier_rejects_a_zoom_rendered_through_two_cameras(self) -> None:
        def broken(record, board_dir, work_dir, reference_step):  # type: ignore[no-untyped-def]
            visuals = _fake_renderer()(record, board_dir, work_dir, reference_step)
            visuals.candidate_zoom = _synthetic_zoom("candidate", matched=False)
            return visuals

        review_board.build_board(self.run_dir, self.board, renderer=broken)
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("do not share a camera matrix", str(caught.exception))

    def test_verifier_rejects_mismatched_zoom_fingerprints(self) -> None:
        review_board.build_board(self.run_dir, self.board, renderer=_fake_renderer())
        summary_path = self.board / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        camera = summary["cards"][0]["changed_region"]["candidate"]["zoom"]["camera"]
        camera["other_orientation_sha256"] = "f" * 64
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("different orientation matrices", str(caught.exception))

    def test_a_card_without_a_zoom_must_say_why(self) -> None:
        def unzoomed(record, board_dir, work_dir, reference_step):  # type: ignore[no-untyped-def]
            visuals = _fake_renderer()(record, board_dir, work_dir, reference_step)
            visuals.candidate_zoom = cr.ZoomPair(
                kind="candidate",
                produced=False,
                reason="no changed region was found, so there is nothing to frame",
            )
            visuals.zoom_source = None
            visuals.zoom_candidate = None
            return visuals

        review_board.build_board(self.run_dir, self.board, renderer=unzoomed)
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("no changed region was found", document)
        self.assertTrue(verify_board(self.board)["ok"])

        summary_path = self.board / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cards"][0]["changed_region"]["candidate"]["zoom"]["reason"] = (
            "a reason the card never states"
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("does not say why", str(caught.exception))


class ChangedRegionMeasurementTest(unittest.TestCase):
    """The callout maths and the zoom framing, without opening any geometry."""

    def test_sub_voxel_change_is_labelled_below_metric_resolution(self) -> None:
        callout = _synthetic_callout("reference")
        self.assertAlmostEqual(callout.volume_delta_mm3, -0.4255, delta=0.002)
        self.assertAlmostEqual(callout.volume_delta_percent, -0.00125, delta=1e-5)
        self.assertEqual(callout.face_delta, 1)
        self.assertEqual(callout.solid_delta, 0)
        self.assertAlmostEqual(callout.voxel_mm, 138.762 / 128.0, places=6)
        self.assertTrue(callout.volume_sub_voxel)
        self.assertTrue(callout.metric_blind)
        self.assertTrue(callout.below_metric_resolution)
        self.assertIn("BELOW METRIC RESOLUTION", callout.detail)

    def test_voxel_falls_back_to_the_source_when_ground_truth_is_closed(self) -> None:
        callout = _synthetic_callout("candidate")
        voxel, basis = cr.metric_voxel(callout.source, None)
        self.assertAlmostEqual(voxel, callout.source.diagonal_mm / 128.0)
        self.assertIn("ground truth not opened", basis)

    def test_crop_window_is_square_inside_the_frame_and_on_the_region(self) -> None:
        camera = SimpleNamespace(
            center_xyz=(0.0, 0.0, 0.0),
            right_xyz=(1.0, 0.0, 0.0),
            up_xyz=(0.0, 1.0, 0.0),
            view_dimensions_xyz=(100.0, 100.0, 100.0),
        )
        left, top, width, height = cr.crop_window(
            ((10.0, 10.0, 0.0), (20.0, 15.0, 0.0)), camera, 768, 768
        )
        self.assertEqual(width, height)
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(left + width, 768)
        self.assertLessEqual(top + height, 768)
        # +x is right and +y is up, so the window sits right of and above centre.
        self.assertGreater(left, 384)
        self.assertLess(top, 384)

    def test_render_size_grows_as_the_region_shrinks(self) -> None:
        self.assertEqual(cr.render_px_for(1.0), cr.ZOOM_OUTPUT_PX)
        self.assertEqual(cr.render_px_for(0.25), 4 * cr.ZOOM_OUTPUT_PX)
        self.assertEqual(cr.render_px_for(0.001), cr.ZOOM_MAX_RENDER_PX)


@unittest.skipUnless(
    CHAMFER_SOURCE.is_file() and CHAMFER_REFERENCE.is_file(),
    "Public-48 source geometry is absent",
)
class SubVoxelRegionTest(unittest.TestCase):
    """Request #13: an edit the official metrics cannot see is still located."""

    def test_chamfer_is_found_only_below_the_metric_threshold(self) -> None:
        source = cr.shape_facts(CHAMFER_SOURCE)
        reference = cr.shape_facts(CHAMFER_REFERENCE)
        self.assertEqual((source.solid_count, source.face_count), (9, 1278))
        self.assertEqual((reference.solid_count, reference.face_count), (9, 1279))
        self.assertAlmostEqual(
            reference.volume_mm3 - source.volume_mm3, -0.4255, delta=0.002
        )
        self.assertAlmostEqual(source.volume_mm3, 33916.710, delta=0.01)
        self.assertAlmostEqual(source.diagonal_mm, 138.762, places=3)

        voxel_mm, _ = cr.metric_voxel(source, reference)
        region = cr.region_diff(CHAMFER_SOURCE, CHAMFER_REFERENCE, voxel_mm=voxel_mm)
        self.assertEqual(
            region.metric_changed_points,
            0,
            "the metric's own 1.5-voxel threshold must find nothing here",
        )
        self.assertTrue(region.changed)
        assert region.detection_threshold_mm is not None
        self.assertLess(region.detection_threshold_mm, region.metric_threshold_mm)
        assert region.centroid_mm is not None and region.extent_mm is not None
        self.assertAlmostEqual(region.centroid_mm[1], -39.95, delta=1.0)
        self.assertAlmostEqual(region.centroid_mm[2], 7.5, delta=0.5)
        self.assertAlmostEqual(max(region.extent_mm), 6.9, delta=1.5)
        cr.clear_caches()


class BoardOutputHygieneTest(unittest.TestCase):
    """A rebuilt board never keeps assets from an earlier build."""

    def test_rebuild_clears_stale_assets(self) -> None:
        with tempfile.TemporaryDirectory(prefix="review-board-stale-") as temporary:
            root = Path(temporary)
            run_dir = _synthetic_run(root)
            board = root / "board"
            review_board.build_board(run_dir, board, renderer=_fake_renderer())
            stale = board / "assets" / "99-case" / "ghost.png"
            _write_png(stale)
            review_board.build_board(run_dir, board, renderer=_fake_renderer())
            self.assertFalse(stale.exists())
            self.assertTrue(verify_board(board)["ok"])
            shutil.rmtree(board)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- #
# Round history, prior human review, and the stable verdict key
# --------------------------------------------------------------------------- #


def _write_round(
    root: Path, number: int, rows: dict[int, tuple[float, float, float]]
) -> Path:
    """One scored ``argus5_r<N>`` directory with the given per-index metrics."""

    run_dir = root / f"argus5_r{number}"
    (run_dir / "cases").mkdir(parents=True, exist_ok=True)
    _write_json(
        run_dir / "scores" / "scores.json",
        {
            "condition": "portfolio_argus",
            "run_dir": str(run_dir),
            "means": {},
            "rows": [
                {
                    "index": index,
                    "request_id": f"REQ{index}",
                    "produced": True,
                    "diff_f1": diff,
                    "vol_f1": vol,
                    "chamfer": chamfer,
                }
                for index, (diff, vol, chamfer) in sorted(rows.items())
            ],
        },
    )
    return run_dir


class RoundHistoryTest(unittest.TestCase):
    """Rounds are discovered from scored artifacts, never from a hardcoded count."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-history-")
        self.root = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_rounds_are_discovered_in_numeric_order_with_round_zero_first(self) -> None:
        _write_round(self.root, 2, {12: (0.30, 0.80, 0.96)})
        _write_round(self.root, 10, {12: (0.40, 0.81, 0.97)})
        _write_round(self.root, 1, {12: (0.20, 0.79, 0.95)})
        rounds = rh.discover_rounds(self.root)
        self.assertEqual([entry.number for entry in rounds], [0, 1, 2, 10])
        self.assertEqual(rounds[0].label, "round 0")

    def test_an_unscored_round_directory_is_ignored(self) -> None:
        (self.root / "argus5_r4" / "cases").mkdir(parents=True)
        self.assertEqual([entry.number for entry in rh.discover_rounds(self.root)], [0])

    def test_deltas_are_measured_against_round_zero_not_the_previous_round(
        self,
    ) -> None:
        _write_round(self.root, 1, {12: (0.5010, 0.7749, 0.9546)})
        _write_round(self.root, 2, {12: (0.2510, 0.7749, 0.9046)})
        history = rh.case_history(12, rh.discover_rounds(self.root))
        assert history is not None
        self.assertEqual(
            [row.label for row in history.rows], ["round 0", "round 1", "round 2"]
        )
        self.assertAlmostEqual(history.rows[1].deltas["diff_f1"] or 0.0, 0.5, places=6)
        self.assertAlmostEqual(history.rows[2].deltas["diff_f1"] or 0.0, 0.25, places=6)
        # Round 2 is worse than round 1 but still better than round 0 on Diff F1,
        # and worse than round 0 on Chamfer.  Round 0 is the only reference.
        self.assertEqual(history.rows[2].direction("diff_f1"), "up")
        self.assertEqual(history.rows[2].direction("chamfer"), "down")
        self.assertEqual(history.rows[2].direction("vol_f1"), "flat")
        self.assertEqual(history.regressions(), ("Chamfer",))

    def test_a_regression_is_rendered_unmissably(self) -> None:
        _write_round(self.root, 1, {29: (0.0000, 0.8399, 0.9848)})
        history = rh.case_history(29, rh.discover_rounds(self.root))
        table = rh.history_table_html(history)
        banner = rh.trend_banner_html(history)
        self.assertIn('<td class="down">', table)
        self.assertIn("-0.0177", table)
        self.assertIn("trend regression", banner)
        self.assertIn("Regression vs round 0", banner)

    def test_a_case_no_round_scored_has_no_history(self) -> None:
        self.assertIsNone(rh.case_history(7, rh.discover_rounds(self.root)))
        self.assertEqual(rh.history_table_html(None), "")
        self.assertEqual(rh.trend_banner_html(None), "")

    def test_round_zero_pins_the_five_judged_requests(self) -> None:
        self.assertEqual(tuple(sorted(rh.ROUND0_BASELINE)), rh.ARGUS5_INDICES)
        self.assertAlmostEqual(rh.ROUND0_BASELINE[2].diff_f1 or 0.0, 0.7564)
        self.assertAlmostEqual(rh.ROUND0_BASELINE[22].vol_f1 or 0.0, 0.9998)

    def test_text_report_flags_the_regression(self) -> None:
        _write_round(self.root, 1, {12: (0.0000, 0.7749, 0.9546)})
        histories = rh.case_histories([12], rh.discover_rounds(self.root))
        text = rh.history_text(histories, {12: "Third rotor blade"})
        self.assertIn("#12 Third rotor blade", text)
        self.assertIn("REGRESSION vs round 0 on: Diff F1", text)


class PriorReviewTest(unittest.TestCase):
    """The human's earlier verdicts are surfaced, labelled, and never fatal."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-prior-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _prior_file(self) -> Path:
        path = self.root / "public48_verdicts.json"
        _write_json(
            path,
            {
                "01": {"verdict": "reject", "note": "holes can be bigger"},
                "04": {"verdict": "accept"},
                "29": {"verdict": "unsure", "note": "belongs to a card that is absent"},
                "bogus": {"verdict": "accept"},
            },
        )
        return path

    def test_verdict_and_note_land_on_their_own_card_as_earlier_feedback(self) -> None:
        payload = review_board.build_board(
            self.run_dir,
            self.board,
            renderer=_fake_renderer(),
            prior_reviews_path=self._prior_file(),
            rounds_root=self.root,
        )
        self.assertEqual(payload["prior_reviews_shown"], 2)
        document = (self.board / "index.html").read_text(encoding="utf-8")
        first = document.index('id="case-01"')
        second = document.index('id="case-04"')
        note_at = document.index("holes can be bigger")
        self.assertLess(first, note_at)
        self.assertLess(note_at, second)
        self.assertIn(
            "Earlier human review - on a PREVIOUS round&#x27;s candidate", document
        )
        self.assertNotIn("belongs to a card that is absent", document)
        self.assertTrue(verify_board(self.board)["ok"])

    def test_a_case_never_reviewed_says_so_rather_than_borrowing_a_verdict(
        self,
    ) -> None:
        path = self.root / "only_one.json"
        _write_json(path, {"01": {"verdict": "accept"}})
        review_board.build_board(
            self.run_dir,
            self.board,
            renderer=_fake_renderer(),
            prior_reviews_path=path,
            rounds_root=self.root,
        )
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("Request #04 was never reviewed in an earlier round.", document)

    def test_a_missing_prior_review_file_is_not_an_error(self) -> None:
        payload = review_board.build_board(
            self.run_dir,
            self.board,
            renderer=_fake_renderer(),
            prior_reviews_path=self.root / "absent.json",
            rounds_root=self.root,
        )
        self.assertEqual(payload["prior_reviews_shown"], 0)
        self.assertTrue(verify_board(self.board)["ok"])

    def test_a_corrupt_prior_review_file_is_not_an_error(self) -> None:
        path = self.root / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        self.assertEqual(rh.load_prior_reviews(path), {})


class StableVerdictKeyTest(unittest.TestCase):
    """One key across rounds, or the human's comments die with the run dir."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-key-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_explicit_key_overrides_the_run_directory_derivation(self) -> None:
        payload = review_board.build_board(
            self.run_dir,
            self.board,
            renderer=_fake_renderer(),
            verdict_key="public48-verdicts-argus5",
            rounds_root=self.root,
        )
        self.assertEqual(payload["verdict_storage_key"], "public48-verdicts-argus5")
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn('var KEY="public48-verdicts-argus5"', document)
        self.assertNotIn('var KEY="public48-verdicts-run"', document)

    def test_the_default_still_follows_the_run_directory(self) -> None:
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )
        self.assertEqual(payload["verdict_storage_key"], "public48-verdicts-run")


# --------------------------------------------------------------------------- #
# Per-case verdict invalidation
# --------------------------------------------------------------------------- #

_JS_RUNTIMES = ("bun", "node", "deno")


def _js_runtime() -> str | None:
    for name in _JS_RUNTIMES:
        found = shutil.which(name)
        if found:
            return found
    return None


class VerdictInvalidationRuleTest(unittest.TestCase):
    """A verdict survives identical geometry and dies on changed geometry."""

    SCENARIOS = (
        {
            "name": "fingerprint match keeps the verdict",
            "current": {"02": "aaa", "12": "bbb"},
            "saved": {"verdict-02": "accept", "verdict-12": "reject"},
            "notes": {"02": "looks right", "12": "wrong blade angle"},
            "fps": {"02": "aaa", "12": "bbb"},
        },
        {
            "name": "fingerprint mismatch clears the verdict and the note",
            "current": {"02": "aaa", "12": "NEW"},
            "saved": {"verdict-02": "accept", "verdict-12": "reject"},
            "notes": {"02": "looks right", "12": "wrong blade angle"},
            "fps": {"02": "aaa", "12": "bbb"},
        },
        {
            "name": "a verdict stored without a fingerprint is stale",
            "current": {"02": "aaa"},
            "saved": {"verdict-02": "accept"},
            "notes": {},
            "fps": {},
        },
        {
            "name": "a case absent from this board is never touched",
            "current": {"12": "NEW"},
            "saved": {"verdict-02": "accept", "verdict-12": "reject"},
            "notes": {"02": "standing hint"},
            "fps": {"02": "aaa", "12": "bbb"},
        },
        {
            "name": "a note alone counts as a review",
            "current": {"29": "NEW"},
            "saved": {},
            "notes": {"29": "teeth are not rounded"},
            "fps": {"29": "old"},
        },
        {
            "name": "an unreviewed card is neither stale nor standing",
            "current": {"21": "ccc"},
            "saved": {},
            "notes": {"21": "   "},
            "fps": {},
        },
    )

    def _classify(self, scenario: dict) -> dict:
        state = rh.classify_verdicts(
            scenario["current"],
            scenario["saved"],
            scenario["notes"],
            scenario["fps"],
        )
        return {
            "saved": state.saved,
            "notes": state.notes,
            "fingerprints": state.fingerprints,
            "stale": list(state.stale),
            "standing": list(state.standing),
            "unreviewed": list(state.unreviewed),
        }

    def test_matching_fingerprint_keeps_the_verdict(self) -> None:
        result = self._classify(self.SCENARIOS[0])
        self.assertEqual(result["standing"], ["02", "12"])
        self.assertEqual(result["stale"], [])
        self.assertEqual(result["saved"]["verdict-02"], "accept")
        self.assertEqual(result["notes"]["12"], "wrong blade angle")

    def test_changed_fingerprint_clears_that_case_only(self) -> None:
        result = self._classify(self.SCENARIOS[1])
        self.assertEqual(result["stale"], ["12"])
        self.assertEqual(result["standing"], ["02"])
        self.assertNotIn("verdict-12", result["saved"])
        self.assertNotIn("12", result["notes"])
        self.assertNotIn("12", result["fingerprints"])
        self.assertEqual(result["saved"]["verdict-02"], "accept")
        self.assertEqual(result["notes"]["02"], "looks right")

    def test_a_verdict_with_no_recorded_fingerprint_is_cleared(self) -> None:
        result = self._classify(self.SCENARIOS[2])
        self.assertEqual(result["stale"], ["02"])
        self.assertEqual(result["saved"], {})

    def test_a_case_not_re_run_keeps_its_standing_verdict(self) -> None:
        result = self._classify(self.SCENARIOS[3])
        self.assertEqual(result["stale"], ["12"])
        self.assertEqual(result["saved"]["verdict-02"], "accept")
        self.assertEqual(result["notes"]["02"], "standing hint")
        self.assertEqual(result["fingerprints"]["02"], "aaa")

    def test_a_note_alone_is_a_review_and_a_blank_note_is_not(self) -> None:
        self.assertEqual(self._classify(self.SCENARIOS[4])["stale"], ["29"])
        unreviewed = self._classify(self.SCENARIOS[5])
        self.assertEqual(unreviewed["unreviewed"], ["21"])
        self.assertEqual(unreviewed["stale"], [])

    def test_the_shipped_javascript_implements_the_same_rule(self) -> None:
        """The page's own code, not a paraphrase of it, is what must be right."""

        runtime = _js_runtime()
        if runtime is None:
            self.skipTest(f"no JavaScript runtime on PATH ({', '.join(_JS_RUNTIMES)})")
        scenarios = [
            {key: value for key, value in scenario.items() if key != "name"}
            for scenario in self.SCENARIOS
        ]
        harness = (
            rh.VERDICT_INVALIDATION_JS
            + "\nvar S="
            + json.dumps(scenarios)
            + ";\nconsole.log(JSON.stringify(S.map(function(s){"
            "return classifyVerdicts(s.current,s.saved,s.notes,s.fps);})));\n"
        )
        with tempfile.TemporaryDirectory(prefix="verdict-js-") as work:
            script = Path(work) / "classify.js"
            script.write_text(harness, encoding="utf-8")
            completed = subprocess.run(
                [runtime, "run", str(script)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        produced = json.loads(completed.stdout.strip().splitlines()[-1])
        expected = [self._classify(scenario) for scenario in self.SCENARIOS]
        self.assertEqual(produced, expected)


class CandidateFingerprintTest(unittest.TestCase):
    """Cards fingerprint their candidate geometry by content, not by run name."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-fingerprint-")
        self.root = Path(self._temporary.name)
        self.run_dir = _synthetic_run(self.root)
        self.board = self.root / "board"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _write_candidate(self, case: str, payload: bytes) -> Path:
        path = self.run_dir / "cases" / case / "run_01" / "candidate.step"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def test_fingerprint_is_the_sha256_of_the_candidate_step(self) -> None:
        path = self._write_candidate(
            "01-3YH2WFSRM22W7DKT-1769773134-1453462", b"ISO-10303-21;\n"
        )
        payload = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        by_index = {card["index"]: card for card in payload["cards"]}
        self.assertEqual(by_index[1]["candidate_fingerprint"], expected)
        self.assertEqual(
            by_index[4]["candidate_fingerprint"], rh.NO_CANDIDATE_FINGERPRINT
        )
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn(f'data-fingerprint="{expected}"', document)
        self.assertIn(f'"01": "{expected}"', document)
        self.assertTrue(verify_board(self.board)["ok"])

    def test_identical_geometry_in_a_new_run_keeps_the_same_fingerprint(self) -> None:
        case = "01-3YH2WFSRM22W7DKT-1769773134-1453462"
        self._write_candidate(case, b"ISO-10303-21;\n")
        first = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )["cards"][0]["candidate_fingerprint"]
        self._write_candidate(case, b"ISO-10303-21;\n")
        same = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )["cards"][0]["candidate_fingerprint"]
        self._write_candidate(case, b"ISO-10303-21;\nDIFFERENT\n")
        changed = review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )["cards"][0]["candidate_fingerprint"]
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_the_page_carries_the_invalidation_rule_and_its_own_storage_slot(
        self,
    ) -> None:
        review_board.build_board(
            self.run_dir,
            self.board,
            renderer=_fake_renderer(),
            verdict_key="public48-verdicts-argus5",
            rounds_root=self.root,
        )
        document = (self.board / "index.html").read_text(encoding="utf-8")
        self.assertIn("function classifyVerdicts(", document)
        self.assertIn('FKEY=KEY+"-fingerprints"', document)
        self.assertIn('data-review-state="01"', document)
        self.assertIn("CHANGED SINCE YOUR LAST REVIEW", document)
        self.assertIn("changed since your last review", document)

    def test_verifier_rejects_a_board_whose_fingerprint_is_not_on_the_page(
        self,
    ) -> None:
        review_board.build_board(
            self.run_dir, self.board, renderer=_fake_renderer(), rounds_root=self.root
        )
        summary_path = self.board / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["cards"][0]["candidate_fingerprint"] = "not-on-the-page"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaises(AssertionError) as caught:
            verify_board(self.board)
        self.assertIn("fingerprint", str(caught.exception))


class RefreshScriptTest(unittest.TestCase):
    """The refresh script auto-detects the newest round and reports the trend."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="review-refresh-")
        self.root = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_the_newest_round_is_selected_numerically(self) -> None:
        _write_round(self.root, 2, {12: (0.3, 0.8, 0.96)})
        _write_round(self.root, 10, {12: (0.4, 0.8, 0.97)})
        resolved = refresh.resolve_run_dir(
            run_dir=None, round_number=None, artifacts_root=self.root
        )
        self.assertEqual(resolved.name, "argus5_r10")

    def test_an_explicit_round_wins_over_auto_detection(self) -> None:
        _write_round(self.root, 2, {12: (0.3, 0.8, 0.96)})
        _write_round(self.root, 10, {12: (0.4, 0.8, 0.97)})
        resolved = refresh.resolve_run_dir(
            run_dir=None, round_number=2, artifacts_root=self.root
        )
        self.assertEqual(resolved.name, "argus5_r2")

    def test_no_round_at_all_is_a_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            refresh.resolve_run_dir(
                run_dir=None, round_number=None, artifacts_root=self.root
            )

    def test_defaults_target_the_five_judged_requests_and_a_stable_key(self) -> None:
        args = refresh.parse_args([])
        self.assertIsNone(args.only_index)
        self.assertEqual(args.verdict_key, "public48-verdicts-argus5")
        self.assertEqual(args.out.name, "argus5_live")
        self.assertFalse(args.no_reference)
        self.assertEqual(rh.ARGUS5_INDICES, (2, 12, 21, 22, 29))

    def test_the_printed_table_names_every_regression(self) -> None:
        _write_round(self.root, 1, {12: (0.0, 0.7749, 0.9546), 2: (0.9, 0.995, 0.9849)})
        text = refresh.round_over_round_text(
            {"cards": [{"index": 12, "title": "Third rotor blade"}]},
            artifacts_root=self.root,
            indices=(2, 12),
        )
        self.assertIn("round 0", text)
        self.assertIn("round 1", text)
        self.assertIn("REGRESSIONS vs round 0: #12 Diff F1", text)
