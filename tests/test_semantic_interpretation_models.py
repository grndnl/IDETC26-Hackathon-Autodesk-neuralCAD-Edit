"""Provider-boundary tests for semantic-first visual interpretation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from src.harnesses.neuralcad.active_perception import CanonicalViewEvidence
from src.harnesses.neuralcad.semantic_interpretation import (
    SemanticInterpretationRequest,
)
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)
from src.harnesses.neuralcad.trace import file_sha256


class _FakeResponses:
    def __init__(self) -> None:
        self.requests = []

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        parsed = kwargs["text_format"].model_validate(
            {
                "decision_class": "semantic_resolution",
                "hypotheses": [
                    {
                        "hypothesis_id": "SH01",
                        "target_kind": "edge_family",
                        "target_role": "the long blade boundary lacking a peer radius",
                        "geometry_query": "long_edge",
                        "visual_cues": ["long straight blade boundary"],
                        "relation_cues": ["compare with already rounded peers"],
                        "focus_instruction": "Inspect all long blade edges together.",
                        "confidence": 0.87,
                    }
                ],
                "rationale": "The target is described by a visual peer relation.",
            }
        )
        return SimpleNamespace(
            id="semantic-response",
            output_parsed=parsed,
            output_text=parsed.model_dump_json(),
            usage={"input_tokens": 300, "output_tokens": 90},
            model_dump=lambda **kwargs: {
                "id": "semantic-response",
                "output_text": parsed.model_dump_json(),
                "usage": {"input_tokens": 300, "output_tokens": 90},
            },
        )


class _FakeClient:
    def __init__(self) -> None:
        self.responses = _FakeResponses()


class OpenAISemanticInterpreterTests(unittest.TestCase):
    def test_interprets_the_scene_before_any_candidate_group_exists(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-semantic-model-") as raw:
            image_path = Path(raw) / "source.png"
            Image.new("RGB", (48, 48), "white").save(image_path)
            request = SemanticInterpretationRequest(
                request_id="blade-semantic",
                instruction=(
                    "One long blade edge is missing a radius; match the rounded peers."
                ),
                source_sha256="a" * 64,
                canonical_views=(
                    CanonicalViewEvidence(
                        name="toprightiso",
                        image_path=str(image_path),
                        image_sha256=file_sha256(image_path),
                    ),
                ),
                solid_count=3,
                face_count=90,
                edge_count=210,
            )
            client = _FakeClient()
            interpreter = OpenAISemanticInterpreter(
                api_key="test",
                client=client,
            )

            interpretation = interpreter.interpret(request)

            self.assertEqual(interpretation.request_id, request.request_id)
            self.assertEqual(
                interpretation.hypotheses[0].geometry_query,
                "long_edge",
            )
            content = client.responses.requests[0]["input"][0]["content"]
            self.assertEqual(
                sum(item["type"] == "input_image" for item in content),
                1,
            )
            record = interpreter.drain_call_records()[0]
            self.assertEqual(record.purpose, "semantic_interpretation")
            self.assertEqual(record.image_paths, (str(image_path.resolve()),))

    def test_request_rejects_private_topology_in_the_instruction(self) -> None:
        with self.assertRaisesRegex(ValueError, "private source topology"):
            SemanticInterpretationRequest(
                request_id="semantic-private",
                instruction="Edit face:0001:0123456789.",
                source_sha256="b" * 64,
                solid_count=1,
                face_count=6,
                edge_count=12,
            )


if __name__ == "__main__":
    unittest.main()
