"""Public-CLI tests for the semantic coverage audit."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "experiments" / "semantic_coverage" / "build_matrix.py"


class SemanticCoverageCliTests(unittest.TestCase):
    def test_builds_all_48_requests_without_reference_geometry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="semantic-coverage-") as raw_dir:
            output_dir = Path(raw_dir) / "audit"
            subprocess.run(
                [
                    sys.executable,
                    str(BUILD_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads((output_dir / "coverage.json").read_text())

        self.assertEqual(payload["request_count"], 48)
        self.assertEqual(len(payload["records"]), 48)
        self.assertFalse(payload["ground_truth_opened"])
        self.assertFalse(payload["source_geometry_opened_for_batch_d"])
        self.assertEqual(
            {record["batch"] for record in payload["records"]},
            {"A", "B", "C", "D"},
        )


if __name__ == "__main__":
    unittest.main()
