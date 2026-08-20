from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.request_contract import (
    CURRENT_CONTRACT_SCHEMA_VERSION,
    RequestClause,
    RequestContract,
    RequestContractStore,
    RequestEnvelope,
    load_contract_data,
)


REQUEST = "Add two 3 mm holes to the left plate."


def envelope() -> RequestEnvelope:
    return RequestEnvelope.create(
        REQUEST, allowed_input_manifest_sha256="a" * 64
    )


def request_clause(
    clause_id: str = "rc-000000",
    *,
    start: int = 0,
    end: int = len(REQUEST),
    dimension: str = "UNKNOWN",
    materiality: str = "GEOMETRY_CHANGING",
) -> RequestClause:
    return RequestClause(
        clause_id=clause_id,
        source="REQUEST",
        source_start=start,
        source_end=end,
        source_text=REQUEST[start:end],
        dimension=dimension,
        statement=REQUEST[start:end],
        materiality=materiality,
    )


class RequestContractTests(unittest.TestCase):
    def test_envelope_and_contract_are_immutable_and_source_bound(self) -> None:
        item = envelope()
        contract = RequestContract.create(
            item,
            clauses=(request_clause(), RequestClause.preservation_default()),
        )

        self.assertEqual(contract.schema_version, CURRENT_CONTRACT_SCHEMA_VERSION)
        self.assertEqual(contract.envelope_sha256, item.content_sha256)
        with self.assertRaises(FrozenInstanceError):
            item.request_text = "changed"  # type: ignore[misc]
        with self.assertRaisesRegex(ValueError, "source_text"):
            RequestClause(
                clause_id="bad",
                source="REQUEST",
                source_start=0,
                source_end=3,
                source_text="wrong",
                dimension="TARGET_ENTITY",
                statement="bad span",
                materiality="GEOMETRY_CHANGING",
            ).validate_source(REQUEST)

    def test_every_contract_requires_harness_preservation_clause(self) -> None:
        with self.assertRaisesRegex(ValueError, "preservation"):
            RequestContract.create(envelope(), clauses=(request_clause(),))

    def test_revision_cannot_delete_relabel_or_weaken_request_coverage(self) -> None:
        item = envelope()
        original = RequestContract.create(
            item,
            clauses=(request_clause(), RequestClause.preservation_default()),
        )
        for replacement in (
            (RequestClause.preservation_default(),),
            (
                replace(request_clause(), dimension="TARGET_ENTITY"),
                RequestClause.preservation_default(),
            ),
            (
                replace(request_clause(), materiality="LOW_IMPACT"),
                RequestClause.preservation_default(),
            ),
        ):
            with self.subTest(replacement=replacement):
                revised = RequestContract.create(item, clauses=replacement)
                with self.assertRaises(WorkbenchFailure):
                    revised.require_non_weakening_from(original, item.request_text)

    def test_revision_may_split_with_complete_exact_span_coverage(self) -> None:
        item = envelope()
        original = RequestContract.create(
            item,
            clauses=(request_clause(), RequestClause.preservation_default()),
        )
        split = RequestContract.create(
            item,
            clauses=(
                request_clause("rc-a", start=0, end=18, dimension="OPERATION_TYPE"),
                request_clause(
                    "rc-b",
                    start=18,
                    end=len(REQUEST),
                    dimension="TARGET_ENTITY",
                ),
                RequestClause.preservation_default(),
            ),
        )

        split.require_non_weakening_from(original, item.request_text)

    def test_v1_contract_projects_to_current_schema(self) -> None:
        old = {
            "schema_version": 1,
            "envelope_sha256": "b" * 64,
            "clauses": [
                {
                    "clause_id": "rc-old",
                    "source": "REQUEST",
                    "source_start": 0,
                    "source_end": 4,
                    "source_text": "Move",
                    "dimension": "OPERATION_TYPE",
                    "statement": "Move",
                },
                RequestClause.preservation_default().to_data(),
            ],
        }

        loaded = load_contract_data(old)

        self.assertEqual(loaded.schema_version, CURRENT_CONTRACT_SCHEMA_VERSION)
        self.assertEqual(loaded.clauses[0].materiality, "GEOMETRY_CHANGING")

    def test_store_is_create_only_revisioned_and_hash_checked(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            item = envelope()
            store = RequestContractStore.initialize(root, item)

            self.assertTrue((root / "request/envelope.json").is_file())
            authority = json.loads(
                (root / "request/contract/authority.json").read_text(encoding="utf-8")
            )["payload"]
            self.assertEqual(authority["authority"], "decision-obligations-v1")
            self.assertEqual(authority["legacy_authority"], False)
            self.assertTrue(
                (root / "request/contract/shadow/revisions/rc-000000.json").is_file()
            )
            self.assertEqual(store.current.schema_version, 2)
            with self.assertRaisesRegex(WorkbenchFailure, "artifact_exists"):
                RequestContractStore.initialize(root, item)

            current_path = root / "request/contract/shadow/current.json"
            payload = json.loads(current_path.read_text(encoding="utf-8"))
            payload["payload"]["clauses"][0]["statement"] = "tampered"
            current_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(WorkbenchFailure, "integrity"):
                store.read_current()


if __name__ == "__main__":
    unittest.main()
