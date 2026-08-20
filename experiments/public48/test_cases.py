"""Unit tests for the canonical Public-48 loader."""

from __future__ import annotations

import json
import unittest

from experiments.public48.cases import LEDGER, load_cases


class CaseLoaderTest(unittest.TestCase):
    def test_loader_matches_all_ledger_request_ids(self) -> None:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        records = ledger["records"]
        expected = {str(record["request_id"]) for record in records}
        cases = load_cases()

        self.assertEqual(len(cases), 48)
        self.assertSetEqual({case.request_id for case in cases}, expected)
        self.assertEqual([case.index for case in cases], list(range(1, 49)))
        by_request = {str(record["request_id"]): record for record in records}
        self.assertTrue(
            all(case.title == by_request[case.request_id]["title"] for case in cases)
        )


if __name__ == "__main__":
    unittest.main()
