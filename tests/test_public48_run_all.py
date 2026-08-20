"""Public CLI and summary tests for the Public-48 portfolio runner."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
from PIL import Image

from experiments.public48 import run_all
from experiments.public48.cases import Case
from experiments.public48.conditions import (
    CONDITIONS,
    COLOR_VIEW_CONDITIONS,
    LIVE_MODEL_CONDITIONS,
    build_portfolio_argus,
    build_portfolio_offline,
)
from src.harnesses.neuralcad.grounded_views import (
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.live_models import MODEL_PROVIDER_ENV
from src.harnesses.neuralcad.models import (
    CandidateDisposition,
    EditTask,
    HarnessResult,
    HarnessStatus,
    RouteStatus,
    RouteTrial,
)


class _PortfolioHarness:
    def run(self, task, output_dir):  # type: ignore[no-untyped-def]
        trials = (
            RouteTrial(
                route="typed_direct",
                status=RouteStatus.PRODUCED,
                disposition=CandidateDisposition.BEST_EFFORT,
                model_calls=2,
                duration_ms=1_000,
                artifact_dir=str(output_dir / "routes" / "typed_direct"),
            ),
            RouteTrial(
                route="script",
                status=RouteStatus.EMPTY,
                disposition=CandidateDisposition.NONE,
                model_calls=3,
                duration_ms=2_000,
                artifact_dir=str(output_dir / "routes" / "script"),
            ),
            RouteTrial(
                route="passthrough",
                status=RouteStatus.PRODUCED,
                disposition=CandidateDisposition.SOURCE_FALLBACK,
                duration_ms=5,
                artifact_dir=str(output_dir / "routes" / "passthrough"),
            ),
        )
        return HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.EXECUTED,
            candidate_disposition=CandidateDisposition.BEST_EFFORT,
            route_trials=trials,
            selected_route="typed_direct",
            artifact_dir=str(output_dir),
        )


class Public48RunAllTest(unittest.TestCase):
    def test_offline_portfolio_keeps_default_routes_and_applies_disable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="public48-route-config-test-") as raw:
            root = Path(raw)
            source_step = root / "source.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(source_step))
            task = EditTask(
                request_id="route-config",
                instruction="Keep the source.",
                step_path=source_step,
            )

            default = build_portfolio_offline(None).run(task, root / "default")
            disabled = build_portfolio_offline(
                None,
                frozenset({"typed_direct"}),
            ).run(task, root / "disabled")

            self.assertEqual(
                tuple(trial.route for trial in default.route_trials),
                ("typed_direct", "passthrough"),
            )
            self.assertEqual(
                tuple(trial.route for trial in disabled.route_trials),
                ("passthrough",),
            )

    def test_repeatable_disabled_routes_are_applied_and_summarized(self) -> None:
        with tempfile.TemporaryDirectory(prefix="public48-run-all-test-") as raw:
            root = Path(raw)
            source_step = root / "source.step"
            source_step.write_bytes(b"synthetic STEP payload")
            case = Case(
                request_id="request-1",
                batch="A",
                difficulty="easy",
                index=1,
                instruction="Make the requested edit.",
                source_step=source_step,
                source_stl_rel="unused-source.stl",
                gt_step=None,
                gt_stl_rel=None,
                title="Synthetic request",
            )
            output = root / "run"
            # The bounded runner builds each harness inside a killable child
            # process, so builder inputs are observed through the filesystem.
            captured_path = root / "captured.json"

            def builder(
                api_key: str | None,
                disabled_routes: frozenset[str],
            ) -> _PortfolioHarness:
                captured_path.write_text(
                    json.dumps(
                        {
                            "api_key": api_key,
                            "disabled_routes": sorted(disabled_routes),
                        }
                    ),
                    encoding="utf-8",
                )
                return _PortfolioHarness()

            arguments = [
                "run_all.py",
                "--condition",
                "portfolio_full_reviewed",
                "--output-dir",
                str(output),
                "--only-request",
                case.request_id,
                "--disable-route",
                "typed_focused",
                "--disable-route",
                "typed_focused",
                "--skip-render-preflight",
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch.object(run_all, "load_cases", return_value=[case]),
                patch.dict(
                    run_all.CONDITIONS,
                    {"portfolio_full_reviewed": builder},
                ),
                patch.object(run_all, "LIVE_MODEL_CONDITIONS", frozenset()),
                patch.object(run_all, "COLOR_VIEW_CONDITIONS", frozenset()),
                patch.object(
                    run_all,
                    "_git_state",
                    return_value={"commit": "test", "branch": "test", "dirty": True},
                ),
                redirect_stdout(io.StringIO()),
            ):
                run_all.main()

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertIsNone(captured["api_key"])
            self.assertEqual(captured["disabled_routes"], ["typed_focused"])
            self.assertEqual(
                summary["disabled_routes"],
                ["typed_focused"],
            )
            self.assertEqual(
                summary["route_yield"],
                {
                    "passthrough": {
                        "produced": 1,
                        "empty": 0,
                        "error": 0,
                        "wins": 0,
                        "model_calls": 0,
                        "total_ms": 5,
                    },
                    "script": {
                        "produced": 0,
                        "empty": 1,
                        "error": 0,
                        "wins": 0,
                        "model_calls": 3,
                        "total_ms": 2_000,
                    },
                    "typed_direct": {
                        "produced": 1,
                        "empty": 0,
                        "error": 0,
                        "wins": 1,
                        "model_calls": 2,
                        "total_ms": 1_000,
                    },
                },
            )


_ROUTE_ORDER = ("typed_focused", "typed_direct", "script", "passthrough")


@dataclass(frozen=True)
class _Layers:
    """Which optional harness layers a condition switches on."""

    reviewer: bool
    decompose: bool
    normalize: dict[str, bool]
    route_names: tuple[str, ...]

    def is_complete(self) -> bool:
        return (
            self.reviewer
            and self.decompose
            and bool(self.normalize)
            and all(self.normalize.values())
        )


class ConditionLayerCompositionTests(unittest.TestCase):
    """Pin which harness layers each portfolio condition actually enables.

    A whole 48-request run was once scored under ``portfolio_normalized`` in the
    belief that it carried the cross-route reviewer. It does not, so every visual
    verdict came back ``unknown`` and selection silently fell back to route order.
    The mistake is invisible in a run's own output, so it is asserted here instead.
    """

    _FAKE_KEY = "sk-construction-only"

    def _layers(self, condition: str) -> _Layers:
        harness = CONDITIONS[condition](self._FAKE_KEY, frozenset())
        routes = getattr(harness, "_routes", None) or ()
        return _Layers(
            reviewer=getattr(harness, "_cross_route_reviewer", None) is not None,
            decompose=bool(getattr(harness, "_decompose_requests", False)),
            normalize={
                route.name: bool(getattr(route.harness, "_normalize_plans", False))
                for route in routes
                if hasattr(route, "harness")
            },
            route_names=tuple(route.name for route in routes),
        )

    def test_each_portfolio_condition_enables_the_layers_its_name_claims(self) -> None:
        typed = ("typed_focused", "typed_direct")
        self.assertEqual(
            self._layers("portfolio_full"),
            _Layers(False, False, dict.fromkeys(typed, False), _ROUTE_ORDER),
        )
        self.assertEqual(
            self._layers("portfolio_normalized"),
            _Layers(False, False, dict.fromkeys(typed, True), _ROUTE_ORDER),
        )
        self.assertEqual(
            self._layers("portfolio_full_reviewed"),
            _Layers(True, False, dict.fromkeys(typed, False), _ROUTE_ORDER),
        )

    def test_portfolio_argus_is_the_only_condition_with_every_layer(self) -> None:
        typed = ("typed_focused", "typed_direct")
        self.assertEqual(
            self._layers("portfolio_argus"),
            _Layers(True, True, dict.fromkeys(typed, True), _ROUTE_ORDER),
        )
        complete = {
            name
            for name in CONDITIONS
            if name in LIVE_MODEL_CONDITIONS and self._layers(name).is_complete()
        }
        self.assertEqual(complete, {"portfolio_argus"})

    def test_portfolio_argus_is_registered_as_live_and_color(self) -> None:
        self.assertIn("portfolio_argus", LIVE_MODEL_CONDITIONS)
        self.assertIn("portfolio_argus", COLOR_VIEW_CONDITIONS)


class ProviderKeyResolutionTests(unittest.TestCase):
    """The announced key must be the key the active transport actually needs."""

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_direct_path_announces_and_reads_the_openai_key(self) -> None:
        env_file = self.root / "openai.env"
        env_file.write_text("GPT_API_KEY=openai-secret\n", encoding="utf-8")
        context = patch.dict(os.environ, {})
        context.start()
        try:
            os.environ.pop(MODEL_PROVIDER_ENV, None)
            with self.assertRaises(ValueError) as raised:
                build_portfolio_argus(None, frozenset())
            self.assertEqual(
                str(raised.exception),
                "portfolio_argus requires GPT_API_KEY or OPENAI_API_KEY",
            )
            self.assertEqual(
                run_all._api_key("portfolio_argus", env_file),
                "openai-secret",
            )
            self.assertEqual(os.environ[MODEL_PROVIDER_ENV], "openai")
        finally:
            context.stop()

    def test_env_file_switch_announces_and_reads_the_openrouter_key(self) -> None:
        env_file = self.root / "router.env"
        env_file.write_text(
            "NEURALCAD_MODEL_PROVIDER=openrouter\n"
            "GPT_API_KEY=openai-secret\n"
            "OPENROUTER_API_KEY=router-secret\n",
            encoding="utf-8",
        )
        context = patch.dict(os.environ, {})
        context.start()
        try:
            os.environ.pop(MODEL_PROVIDER_ENV, None)
            self.assertEqual(
                run_all._api_key("portfolio_argus", env_file),
                "router-secret",
            )
            self.assertEqual(os.environ[MODEL_PROVIDER_ENV], "openrouter")
            with self.assertRaises(ValueError) as raised:
                build_portfolio_argus(None, frozenset())
            self.assertEqual(
                str(raised.exception),
                "portfolio_argus requires OPENROUTER_API_KEY",
            )
        finally:
            context.stop()


class AppearanceViewDerivationTests(unittest.TestCase):
    """The camera each supplied colour view is published under must be derived.

    The public-48 sources ship one colour render per camera under the dataset's
    own naming, and that naming agrees with this harness's for only about half
    the corpus: a single fixed rotation applied to every case is right for one
    half and wrong for the other. These tests build a source, render it, and hand
    the renders back under a chosen naming, so the derivation has to recover that
    naming from the pixels -- and has to refuse when a symmetric part makes two
    namings indistinguishable.
    """

    # The rotation the runner used to apply to every case, harness camera name ->
    # dataset file suffix. Kept here as a fixture, not as a rule.
    _ROTATED = {
        "front": "top",
        "back": "bottom",
        "top": "back",
        "bottom": "front",
        "left": "left",
        "right": "right",
    }

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="appearance-derivation-")
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _supply(self, solid, naming: dict[str, str], stem: str) -> Path:  # type: ignore[no-untyped-def]
        """Export one solid and publish its own renders under ``naming``."""

        source = self.root / f"{stem}.step"
        cq.exporters.export(solid, str(source))
        packet = build_grounded_view_packet(
            EditTask(request_id=stem, instruction="none", step_path=source),
            canonical_camera_set(),
            self.root / f"{stem}_renders",
            marker_mode="none",
            width=run_all.DERIVATION_RENDER_PX,
            height=run_all.DERIVATION_RENDER_PX,
        )
        renders = {
            view.camera.spec.name: Path(view.plain_path) for view in packet.views
        }
        for camera, suffix in {**naming, "toprightiso": "toprightiso"}.items():
            Image.open(renders[camera]).convert("RGB").save(
                source.with_name(f"{stem}_{suffix}.jpg"),
                quality=95,
            )
        return source

    @staticmethod
    def _asymmetric():  # type: ignore[no-untyped-def]
        """A solid with no non-trivial rotational symmetry of its outlines."""

        return (
            cq.Workplane("XY")
            .box(30, 20, 8)
            .union(cq.Workplane("XY").box(8, 8, 18).translate((11, 6, 13)))
            .union(cq.Workplane("XY").box(14, 5, 5).translate((-8, -7.5, 6.5)))
            .union(cq.Workplane("XY").box(5, 14, 5).translate((13, -3, -6.5)))
        )

    @staticmethod
    def _cameras(views: dict[str, Path]) -> dict[str, str]:
        """Map each supplied file suffix to the camera name it is published under."""

        return {
            path.stem.rsplit("_", 1)[1]: key.split("_", 2)[2]
            for key, path in views.items()
        }

    def test_leaves_a_matching_convention_alone(self) -> None:
        identity = {name: name for name in run_all._orthographic_axes()}
        source = self._supply(self._asymmetric(), identity, "matching")

        views = self._appearance_views(source)

        self.assertEqual(
            self._cameras(views),
            {
                "toprightiso": "toprightiso",
                "front": "front",
                "back": "back",
                "top": "top",
                "bottom": "bottom",
                "left": "left",
                "right": "right",
            },
        )

    def test_recovers_a_rotated_convention(self) -> None:
        source = self._supply(self._asymmetric(), self._ROTATED, "rotated")

        views = self._appearance_views(source)

        # The file the dataset calls ``top`` is the view from the front, and the
        # file it calls ``front`` is the view from below.
        self.assertEqual(
            self._cameras(views),
            {
                "toprightiso": "toprightiso",
                "top": "front",
                "bottom": "back",
                "back": "top",
                "front": "bottom",
                "left": "left",
                "right": "right",
            },
        )

    def test_refuses_to_name_what_a_symmetric_part_cannot_decide(self) -> None:
        identity = {name: name for name in run_all._orthographic_axes()}
        source = self._supply(cq.Workplane("XY").box(10, 12, 14), identity, "symmetric")

        record = run_all._derive_appearance_view_names(source, self.root / "cache")
        views = self._appearance_views(source)

        # A rectangular block's six outlines are matched equally well by four
        # different relabelings, so no axis view can be named from them.
        self.assertGreater(record["plausible_relabelings"], 1)
        self.assertEqual(
            self._cameras(views),
            {
                "toprightiso": "toprightiso",
                "front": run_all.UNKNOWN_CAMERA_LABEL,
                "back": run_all.UNKNOWN_CAMERA_LABEL,
                "top": run_all.UNKNOWN_CAMERA_LABEL,
                "bottom": run_all.UNKNOWN_CAMERA_LABEL,
                "left": run_all.UNKNOWN_CAMERA_LABEL,
                "right": run_all.UNKNOWN_CAMERA_LABEL,
            },
        )
        # Every unnamed key still carries its position, and no two collide.
        self.assertEqual(len(views), len(run_all.DATASET_VIEW_ORDER))
        self.assertEqual(
            sorted(views),
            [
                f"color_{index:02d}_{camera}"
                for index, camera in enumerate(
                    (
                        "toprightiso",
                        *([run_all.UNKNOWN_CAMERA_LABEL] * 6),
                    )
                )
            ],
        )

    def test_refuses_the_oblique_view_the_dataset_did_not_render_here(self) -> None:
        identity = {name: name for name in run_all._orthographic_axes()}
        source = self._supply(self._asymmetric(), identity, "oblique")
        # Replace the oblique file with a different camera's render: the dataset's
        # own oblique camera is not this harness's on any public-48 source.
        Image.open(source.with_name("oblique_left.jpg")).save(
            source.with_name("oblique_toprightiso.jpg"),
            quality=95,
        )

        views = self._appearance_views(source)

        self.assertEqual(
            self._cameras(views)["toprightiso"],
            run_all.UNKNOWN_CAMERA_LABEL,
        )

    def test_derivation_is_cached_per_source_and_reused(self) -> None:
        source = self._supply(self._asymmetric(), self._ROTATED, "cached")
        cache_root = self.root / "cache"

        first = run_all._appearance_views(source, cache_root)
        records = sorted(cache_root.rglob("view_names.json"))
        self.assertEqual(len(records), 1)
        self.assertIn(run_all.file_sha256(source), records[0].parts)
        # Discard the renders the first call made: a second call must answer from
        # the cached derivation without paying for them again.
        for render in records[0].parent.glob("canonical/*.png"):
            render.unlink()

        second = run_all._appearance_views(source, cache_root)

        self.assertEqual(first, second)
        self.assertFalse(sorted(records[0].parent.glob("canonical/*.png")))

    def _appearance_views(self, source: Path) -> dict[str, Path]:
        return run_all._appearance_views(source, self.root / "cache")


if __name__ == "__main__":
    unittest.main()
