from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from src.cad_workbench.critic_tools import CriticToolExecution
from src.cad_workbench.late_commitment_review_protocol import ReviewProtocol
from src.cad_workbench.openai_config import OpenAIOrchestratorConfig
from src.cad_workbench.run_ledger import RunLedger


def _response(response_id: str, payload: object, *, tokens: tuple[int, int] = (20, 10)):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text=payload if isinstance(payload, str) else json.dumps(payload),
        output=[],
        usage=SimpleNamespace(
            input_tokens=tokens[0],
            output_tokens=tokens[1],
            input_tokens_details=SimpleNamespace(cached_tokens=2),
        ),
    )


def _tool_response(response_id: str):
    return SimpleNamespace(
        id=response_id,
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="call-1",
                name="critic_python_eval",
                arguments=json.dumps({"expression": "1 + 1"}),
            )
        ],
        usage=SimpleNamespace(
            input_tokens=7,
            output_tokens=3,
            input_tokens_details=SimpleNamespace(cached_tokens=1),
        ),
    )


class _Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create_response(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class _Router:
    analysis_tools_available = True

    def __init__(self, *, fail=False):
        self.fail = fail
        self.calls = []
        self.closed = False

    def execute(self, call_id, name, arguments):
        self.calls.append((call_id, name, arguments))
        if self.fail:
            raise RuntimeError("renderer worker exited")
        return CriticToolExecution(
            call_id,
            name,
            json.dumps(json.loads(arguments), sort_keys=True, separators=(",", ":")),
            {"ok": True, "result": {"value": 2}, "error": None},
        )

    def close(self):
        self.closed = True


def _validator(response):
    payload = json.loads(response.output_text)
    if payload != {"answer": "ok"}:
        raise ValueError("answer must be ok")
    return payload


class ReviewProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "case"
        self.config = OpenAIOrchestratorConfig.live_one_case(
            model="gpt-5.6-sol",
            architecture_profile="late_commitment_portfolio_v2",
        )
        self.ledger = RunLedger.initialize(
            self.root, task_id="review-task", config=self.config
        )
        self.packet = {"packet_id": "packet-1", "immutable": [1, 2, 3]}

    def execute_protocol(self, responses, *, router=None, config=None):
        transport = _Transport(responses)
        selected_router = router or _Router()
        result = ReviewProtocol(
            config or self.config, self.ledger, transport
        ).run(
            phase="portfolio_selection",
            packet=self.packet,
            tools=[{"type": "function", "name": "critic_python_eval"}],
            router=selected_router,
            validator=_validator,
        )
        return result, transport, selected_router

    def test_valid_response_records_phase_usage_and_closes_router(self) -> None:
        result, transport, router = self.execute_protocol(
            [_response("r-1", {"answer": "ok"})]
        )

        self.assertEqual(result.status, "VALIDATED")
        self.assertEqual(result.payload, {"answer": "ok"})
        self.assertEqual(result.response_ids, ("r-1",))
        self.assertEqual(result.usage.to_data(), {
            "input_tokens": 20,
            "cached_input_tokens": 2,
            "output_tokens": 10,
        })
        self.assertEqual(result.correction_count, 0)
        self.assertTrue(router.closed)
        self.assertEqual(len(transport.requests), 1)
        events = [
            json.loads(line)
            for line in (self.root / "openai_events.jsonl").read_text().splitlines()
        ]
        usage = next(item for item in events if item["kind"] == "agent_usage")
        self.assertEqual(usage["agent_role"], "selection_reviewer")
        self.assertEqual(usage["review_phase"], "portfolio_selection")

    def test_tool_chain_uses_previous_response_and_accounts_for_both_calls(self) -> None:
        result, transport, router = self.execute_protocol(
            [_tool_response("r-tool"), _response("r-final", {"answer": "ok"})]
        )

        self.assertEqual(result.status, "VALIDATED")
        self.assertEqual(result.response_ids, ("r-tool", "r-final"))
        self.assertEqual(result.tool_call_count, 1)
        self.assertEqual(result.usage.input_tokens, 27)
        self.assertEqual(result.usage.output_tokens, 13)
        self.assertEqual(transport.requests[1]["previous_response_id"], "r-tool")
        self.assertEqual(len(router.calls), 1)

    def test_malformed_response_gets_one_fresh_full_packet_correction(self) -> None:
        result, transport, _ = self.execute_protocol(
            [_response("r-bad", {"answer": "bad"}), _response("r-ok", {"answer": "ok"})]
        )

        self.assertEqual(result.status, "VALIDATED")
        self.assertEqual(result.correction_count, 1)
        self.assertNotIn("previous_response_id", transport.requests[1])
        correction = json.loads(
            transport.requests[1]["input"][0]["content"][0]["text"]
        )
        self.assertEqual(correction["review_packet"], self.packet)
        self.assertIn("answer must be ok", correction["contract_correction"]["error"])

    def test_second_malformed_response_is_typed_protocol_unavailable(self) -> None:
        result, transport, _ = self.execute_protocol(
            [_response("r-bad-1", "not-json"), _response("r-bad-2", "still-not-json")]
        )

        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(result.limitation_code, "REVIEW_PROTOCOL_UNAVAILABLE")
        self.assertEqual(result.correction_count, 1)
        self.assertEqual(len(transport.requests), 2)
        self.assertEqual(result.usage.input_tokens, 40)

    def test_refusal_uses_fresh_correction(self) -> None:
        refused = SimpleNamespace(
            id="r-refused",
            status="completed",
            output_text="",
            output=[SimpleNamespace(type="refusal", content=[])],
            usage=SimpleNamespace(
                input_tokens=5,
                output_tokens=1,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )
        result, transport, _ = self.execute_protocol(
            [refused, _response("r-ok", {"answer": "ok"})]
        )

        self.assertEqual(result.status, "VALIDATED")
        self.assertEqual(result.correction_count, 1)
        self.assertNotIn("previous_response_id", transport.requests[1])

    def test_repeated_worker_exception_is_typed_infrastructure_unavailable(self) -> None:
        result, transport, _ = self.execute_protocol(
            [RuntimeError("worker crashed"), RuntimeError("worker crashed again")]
        )

        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(
            result.limitation_code, "REVIEW_INFRASTRUCTURE_UNAVAILABLE"
        )
        self.assertEqual(result.infrastructure_retry_count, 1)
        self.assertIn("RuntimeError", result.limitation)
        self.assertEqual(len(transport.requests), 2)

    def test_cost_exhaustion_makes_no_api_call(self) -> None:
        tiny = replace(self.config, max_estimated_cost_usd=1e-12)
        result, transport, _ = self.execute_protocol([], config=tiny)

        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(result.limitation_code, "COST_BUDGET_EXHAUSTED")
        self.assertEqual(transport.requests, [])


if __name__ == "__main__":
    unittest.main()
