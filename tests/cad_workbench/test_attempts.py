from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.attempts import AttemptStore, select_canonical_attempt
from src.cad_workbench.contracts import WorkbenchFailure


class AttemptStoreTests(unittest.TestCase):
    def test_lineage_cost_and_success_selection_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            store = AttemptStore(Path(raw) / "case-a", request_id="a")
            first = store.create(configuration_sha256="config")
            store.finalize(
                first.attempt_id,
                state="FAILED",
                stop_reason="display",
                estimated_cost_usd=1.25,
            )
            second = store.create(configuration_sha256="config")
            store.finalize(
                second.attempt_id,
                state="SUCCEEDED",
                stop_reason="finalized",
                estimated_cost_usd=2.5,
            )
            third = store.create(configuration_sha256="config")
            store.finalize(
                third.attempt_id,
                state="FAILED",
                stop_reason="critic",
                estimated_cost_usd=0.5,
            )

            records = store.records()
            self.assertEqual(records[1].parent_attempt_id, first.attempt_id)
            self.assertEqual(records[2].parent_attempt_id, second.attempt_id)
            self.assertEqual(
                select_canonical_attempt(list(reversed(records))).attempt_id,
                second.attempt_id,
            )
            self.assertEqual(store.write_canonical().attempt_id, second.attempt_id)
            self.assertEqual(store.accumulated_cost_usd, 4.25)

    def test_configuration_change_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            store = AttemptStore(Path(raw) / "case-a", request_id="a")
            store.create(configuration_sha256="first")
            with self.assertRaisesRegex(WorkbenchFailure, "configuration"):
                store.create(configuration_sha256="second")


if __name__ == "__main__":
    unittest.main()
