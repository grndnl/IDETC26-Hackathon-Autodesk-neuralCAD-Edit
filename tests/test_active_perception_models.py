"""Provider-interface tests for the visual target-grounding adapter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from src.harnesses.neuralcad.active_perception import (
    CanonicalViewEvidence,
    FocusHypothesis,
    FocusOutcome,
    FocusRequest,
)
from src.harnesses.neuralcad.active_perception_models import OpenAIFocusJudge
from src.harnesses.neuralcad.trace import file_sha256


class _FakeResponses:
    def __init__(self, on_parse=None) -> None:
        self.requests = []
        self.on_parse = on_parse

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        if self.on_parse is not None:
            self.on_parse()
        parsed = kwargs["text_format"].model_validate(
            {
                "outcome": "focused",
                "group_ids": ["TG02"],
                "rationale": "The second marker is on the requested front-center finish.",
            }
        )
        return SimpleNamespace(
            id="focus-response",
            output_parsed=parsed,
            output_text=parsed.model_dump_json(),
            usage={"input_tokens": 101, "output_tokens": 29},
            model_dump=lambda **kwargs: {
                "id": "focus-response",
                "output_text": parsed.model_dump_json(),
                "usage": {"input_tokens": 101, "output_tokens": 29},
            },
        )


class _FakeClient:
    def __init__(self, on_parse=None) -> None:
        self.responses = _FakeResponses(on_parse)


class _TruncatedOnceResponses(_FakeResponses):
    def parse(self, **kwargs):
        if not self.requests:
            self.requests.append(kwargs)
            raise ValueError("structured response ended before its closing brace")
        return super().parse(**kwargs)


class OpenAIFocusJudgeTests(unittest.TestCase):
    def test_focus_request_rejects_private_topology_at_public_boundary(self) -> None:
        with self.assertRaisesRegex(ValueError, "private source topology"):
            FocusRequest(
                request_id="focus-private-topology",
                instruction="Choose the marked edge.",
                source_sha256="a" * 64,
                hypotheses=(
                    FocusHypothesis(
                        group_id="TG01",
                        member_kind="edge",
                        member_count=1,
                        semantic_summary=(
                            "Candidate edge:0001:0123456789 is the target."
                        ),
                    ),
                ),
            )

    def test_chooses_from_redacted_groups_and_records_images(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-focus-model-") as raw:
            image_path = Path(raw) / "global.png"
            Image.new("RGB", (32, 32), "white").save(image_path)
            request = FocusRequest(
                request_id="focus-model",
                instruction="Replace the front-center fillet with a chamfer.",
                source_sha256="a" * 64,
                canonical_views=(
                    CanonicalViewEvidence(
                        name="global_iso",
                        image_path=str(image_path),
                        image_sha256=file_sha256(image_path),
                    ),
                ),
                hypotheses=(
                    FocusHypothesis(
                        group_id="TG01",
                        member_kind="face",
                        member_count=1,
                        semantic_summary="First marked finish.",
                        marker_ids=("C01",),
                    ),
                    FocusHypothesis(
                        group_id="TG02",
                        member_kind="face",
                        member_count=1,
                        semantic_summary="Second marked finish.",
                        marker_ids=("C02",),
                    ),
                ),
            )
            client = _FakeClient()
            judge = OpenAIFocusJudge(api_key="test", client=client)

            decision = judge.choose(request)

            self.assertEqual(decision.outcome, FocusOutcome.FOCUSED)
            self.assertEqual(decision.group_ids, ("TG02",))
            content = client.responses.requests[0]["input"][0]["content"]
            self.assertEqual(
                sum(item["type"] == "input_image" for item in content),
                1,
            )
            self.assertIn(
                "requested feature does not exist yet",
                client.responses.requests[0]["instructions"],
            )
            record = judge.drain_call_records()[0]
            self.assertEqual(record.purpose, "target_grounding")
            self.assertEqual(record.image_paths, (str(image_path.resolve()),))

    def test_records_the_exact_image_payload_when_file_changes_during_call(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="neuralcad-focus-mutation-") as raw:
            image_path = Path(raw) / "global.png"
            Image.new("RGB", (32, 32), "white").save(image_path)
            sent_sha256 = file_sha256(image_path)
            request = FocusRequest(
                request_id="focus-mutation",
                instruction="Choose the marked edge.",
                source_sha256="a" * 64,
                canonical_views=(
                    CanonicalViewEvidence(
                        name="global_iso",
                        image_path=str(image_path),
                        image_sha256=sent_sha256,
                    ),
                ),
                hypotheses=(
                    FocusHypothesis(
                        group_id="TG02",
                        member_kind="edge",
                        member_count=1,
                        semantic_summary="One marked edge.",
                    ),
                ),
            )

            def mutate_image() -> None:
                Image.new("RGB", (32, 32), "black").save(image_path)

            judge = OpenAIFocusJudge(
                api_key="test",
                client=_FakeClient(on_parse=mutate_image),
            )

            judge.choose(request)

            record = judge.drain_call_records()[0]
            self.assertEqual(record.image_sha256, (sent_sha256,))
            self.assertNotEqual(file_sha256(image_path), sent_sha256)

    def test_retries_one_transient_structured_response_failure(self) -> None:
        request = FocusRequest(
            request_id="focus-retry",
            instruction="Choose the marked edge.",
            source_sha256="a" * 64,
            hypotheses=(
                FocusHypothesis(
                    group_id="TG02",
                    member_kind="edge",
                    member_count=1,
                    semantic_summary="One marked edge.",
                ),
            ),
        )
        responses = _TruncatedOnceResponses()
        client = SimpleNamespace(responses=responses)
        judge = OpenAIFocusJudge(api_key="test", client=client)

        decision = judge.choose(request)

        self.assertEqual(decision.group_ids, ("TG02",))
        self.assertEqual(len(responses.requests), 2)
        records = judge.drain_call_records()
        self.assertEqual(len(records), 2)
        self.assertIsNotNone(records[0].error)
        self.assertIsNone(records[1].error)


if __name__ == "__main__":
    unittest.main()
