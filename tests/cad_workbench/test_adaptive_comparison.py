from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.run_adaptive_pilot import PairResult
from scripts.summarize_adaptive_comparison import summarize_pairs, write_summary


def outcome(
    profile: str,
    *,
    valid: bool | None,
    cost: float | None,
    latency: float | None,
) -> dict[str, object]:
    return {
        "request_id": "request-1",
        "profile_label": profile,
        "structural_validity": valid,
        "packet_ingestible": valid,
        "completion_status": "finalized" if valid else "failed",
        "explicit_clause_failures": [],
        "unsupported_context_detected": None,
        "retained_blockers": [],
        "false_finalization": None,
        "strict_block": False,
        "unverified_selection": False,
        "usage_by_stage": {},
        "estimated_cost_usd": cost,
        "candidate_trial_count": 0,
        "render_count": 0,
        "latency_seconds": latency,
        "frozen_artifact_manifest_path": "/tmp/manifest.json",
        "offline_metric_paths": [],
    }


class AdaptiveComparisonTests(unittest.TestCase):
    def test_summary_reports_matched_process_deltas_without_invented_score(self) -> None:
        pair = PairResult(
            request_id="request-1",
            baseline=outcome(
                "published_autodesk", valid=True, cost=1.25, latency=10.0
            ),
            adaptive=outcome(
                "adaptive_workbench", valid=True, cost=2.0, latency=13.0
            ),
        )

        summary = summarize_pairs([pair])

        self.assertEqual(summary["pair_count"], 1)
        self.assertEqual(summary["matched_pair_count"], 1)
        self.assertFalse(summary["aggregate_score_defined"])
        deltas = summary["matched_numeric_deltas"]
        self.assertEqual(deltas["estimated_cost_usd"]["mean"], 0.75)
        self.assertEqual(deltas["latency_seconds"]["mean"], 3.0)
        self.assertEqual(
            summary["process_outcomes"]["adaptive_workbench"][
                "structural_validity"
            ]["true"],
            1,
        )

    def test_summary_preserves_missing_values_and_writer_is_create_only(self) -> None:
        pair = PairResult(
            request_id="request-1",
            baseline=outcome(
                "published_autodesk", valid=None, cost=None, latency=None
            ),
            adaptive=outcome(
                "adaptive_workbench", valid=False, cost=0.5, latency=2.0
            ),
        )
        summary = summarize_pairs([pair])
        self.assertEqual(
            summary["process_outcomes"]["published_autodesk"][
                "structural_validity"
            ]["missing"],
            1,
        )
        self.assertNotIn("estimated_cost_usd", summary["matched_numeric_deltas"])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "summary.json"
            write_summary(summary, output)
            self.assertTrue(output.is_file())
            with self.assertRaises(FileExistsError):
                write_summary(summary, output)


if __name__ == "__main__":
    unittest.main()
