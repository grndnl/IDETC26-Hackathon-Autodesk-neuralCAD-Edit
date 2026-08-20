"""The script route must name every image after the camera that rendered it.

The public-48 inputs ship colour renders whose file names follow the dataset's
own camera convention, and that convention disagrees with this harness's for
half the source models: ``<stem>_front.jpg`` is the view from below on the
espresso machine of request 22, and ``<stem>_top.jpg`` is its front. The runner
reconciles the two and publishes the reconciled name as the source-view key, so
these tests pin the label the model is shown to that key -- and, for the neutral
channel, to the camera the renderer actually placed.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cadquery as cq
from PIL import Image

from src.harnesses.neuralcad import EditTask, Harness
from src.harnesses.neuralcad.grounded_views import canonical_camera_set
from src.harnesses.neuralcad.routes.passthrough import PassthroughRoute
from src.harnesses.neuralcad.routes.script import (
    OpenAIScriptModel,
    ScriptProposal,
    ScriptRequest,
    ScriptRoute,
)
from src.harnesses.neuralcad.trace import file_sha256

# semantic camera name -> dataset file suffix, as experiments/public48/run_all.py
# reconciles them for the rotated half of the corpus.
PUBLIC48_ROTATION = {
    "toprightiso": "toprightiso",
    "front": "top",
    "back": "bottom",
    "top": "back",
    "bottom": "front",
    "left": "left",
    "right": "right",
}


class _CapturingScriptModel:
    name = "capturing-script-model"

    def __init__(self) -> None:
        self.requests: list[ScriptRequest] = []

    def propose(self, request: ScriptRequest) -> ScriptProposal:
        self.requests.append(request)
        return ScriptProposal(
            script="import cadquery as cq\nresult = cq.importers.importStep(SOURCE_STEP)\n"
        )

    def drain_call_records(self) -> tuple[object, ...]:
        return ()


class _FakeScriptCompletions:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs):  # type: ignore[no-untyped-def]
        self.requests.append(kwargs)
        proposal = ScriptProposal(script="result = cq.Workplane('XY').box(1, 1, 1)")
        return SimpleNamespace(
            id="script-response",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=proposal.model_dump_json())
                )
            ],
            usage={"prompt_tokens": 11, "completion_tokens": 3},
        )


class _FakeScriptClient:
    def __init__(self) -> None:
        self.completions = _FakeScriptCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def _image_labels(sent: dict[str, Any]) -> list[str]:
    """Recover the text label that immediately precedes each attached image."""

    content = sent["messages"][1]["content"]
    labels: list[str] = []
    for index, item in enumerate(content):
        if item["type"] == "image_url":
            labels.append(content[index - 1]["text"])
    return labels


class ScriptRouteViewLabelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="script-view-label-")
        self.root = Path(self.temporary.name)
        self.source_step = self.root / "source.step"
        cq.exporters.export(
            cq.Workplane("XY").box(10, 12, 14),
            str(self.source_step),
        )
        # Colour views keyed by the reconciled camera name but stored under the
        # dataset's rotated file name, exactly as the public-48 runner supplies
        # them. Four of the seven stems therefore name the wrong camera.
        self.colored: dict[str, Path] = {}
        for index, (name, suffix) in enumerate(PUBLIC48_ROTATION.items()):
            path = self.root / f"part_{suffix}.jpg"
            Image.new("RGB", (24, 24), (index * 30, 40, 200 - index * 20)).save(path)
            self.colored[f"color_{index:02d}_{name}"] = path
        self.task = EditTask(
            request_id="script-view-label",
            instruction="Keep the source geometry.",
            step_path=self.source_step,
            source_views=self.colored,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_route_labels_colour_views_by_reconciled_camera_not_file_stem(self) -> None:
        model = _CapturingScriptModel()
        output = self.root / "labelled"

        Harness(routes=(ScriptRoute(model=model), PassthroughRoute())).run(
            self.task,
            output,
        )

        self.assertEqual(len(model.requests), 1)
        request = model.requests[0]
        self.assertEqual(request.colored_view_names, tuple(sorted(self.colored)))
        self.assertEqual(
            request.colored_view_paths,
            tuple(str(self.colored[name]) for name in sorted(self.colored)),
        )

        labels = dict(request.labelled_views())["COLORED"]
        rotated = []
        for name, path in labels:
            camera = name.split("_", 2)[2]
            suffix = Path(path).stem.removeprefix("part_")
            # The label must name the camera the pixels came from ...
            self.assertEqual(PUBLIC48_ROTATION[camera], suffix)
            # ... which for four of the seven is not what the file is called.
            if camera != suffix:
                rotated.append(camera)
        self.assertEqual(sorted(rotated), ["back", "bottom", "front", "top"])

        # The request is preserved on disk with the names attached to the paths.
        written = json.loads(
            (output / "routes/script/attempt_01/request.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(written["colored_view_names"], list(sorted(self.colored)))

    def test_route_names_every_neutral_view_after_the_camera_that_rendered_it(
        self,
    ) -> None:
        model = _CapturingScriptModel()
        output = self.root / "neutral"

        Harness(routes=(ScriptRoute(model=model), PassthroughRoute())).run(
            self.task,
            output,
        )

        request = model.requests[0]
        cameras = canonical_camera_set()
        self.assertEqual(
            request.neutral_view_names,
            tuple(f"{camera.sequence_index:02d}_{camera.name}" for camera in cameras),
        )
        # The renderer writes each plain view under the camera it was placed at,
        # so the published name and the produced file must still agree.
        for name, path in zip(
            request.neutral_view_names, request.neutral_view_paths, strict=True
        ):
            self.assertEqual(Path(path).stem, name)
            self.assertTrue(Path(path).is_file())

    def test_prompt_announces_each_image_with_its_declared_camera(self) -> None:
        names = tuple(sorted(self.colored))
        paths = tuple(str(self.colored[name]) for name in names)
        request = ScriptRequest(
            request_id="prompt-labels",
            instruction="Keep the source geometry.",
            source_step=str(self.source_step),
            source_sha256=file_sha256(self.source_step),
            compact_inventory={"solid_groups": []},
            neutral_view_paths=paths,
            colored_view_paths=paths,
            neutral_view_names=names,
            colored_view_names=names,
            attempt=1,
        )
        client = _FakeScriptClient()

        OpenAIScriptModel("secret", client=client).propose(request)

        labels = _image_labels(client.completions.requests[0])
        self.assertEqual(len(labels), 14)
        self.assertEqual(labels[1], "NEUTRAL SOURCE VIEW 02: color_01_front")
        self.assertEqual(labels[8], "COLORED SOURCE VIEW 02: color_01_front")
        # That image is the file the dataset calls "top"; the stem must not leak.
        self.assertTrue(paths[1].endswith("part_top.jpg"))
        self.assertNotIn("part_top", " ".join(labels))
        self.assertNotIn("part_front", " ".join(labels))

    def test_unnamed_views_are_labelled_by_position_never_by_file_stem(self) -> None:
        paths = tuple(str(self.colored[name]) for name in sorted(self.colored))
        request = ScriptRequest(
            request_id="unnamed",
            instruction="Keep the source geometry.",
            source_step=str(self.source_step),
            source_sha256=file_sha256(self.source_step),
            compact_inventory={"solid_groups": []},
            neutral_view_paths=paths,
            colored_view_paths=paths,
            attempt=1,
        )
        client = _FakeScriptClient()

        OpenAIScriptModel("secret", client=client).propose(request)

        labels = _image_labels(client.completions.requests[0])
        self.assertEqual(labels[0], "NEUTRAL SOURCE VIEW 01: view_01")
        self.assertEqual(labels[7], "COLORED SOURCE VIEW 01: view_01")
        for stem in ("part_front", "part_top", "part_back", "part_bottom"):
            self.assertNotIn(stem, " ".join(labels))

    def test_a_name_that_labels_no_image_is_rejected(self) -> None:
        paths = tuple(str(self.colored[name]) for name in sorted(self.colored))
        with self.assertRaises(ValueError):
            ScriptRequest(
                request_id="mismatched",
                instruction="Keep the source geometry.",
                source_step=str(self.source_step),
                source_sha256=file_sha256(self.source_step),
                compact_inventory={"solid_groups": []},
                neutral_view_paths=paths,
                colored_view_paths=paths,
                neutral_view_names=paths[:3],
                attempt=1,
            )


if __name__ == "__main__":
    unittest.main()
