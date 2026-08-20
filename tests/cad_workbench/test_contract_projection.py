from __future__ import annotations

import unittest

from src.cad_workbench.contract_projection import (
    active_contract_projection,
    derive_shadow_contract,
    shadow_contract_metrics,
)
from src.cad_workbench.grounding import GroundedClause
from src.cad_workbench.request_contract import RequestEnvelope


def envelope(text: str) -> RequestEnvelope:
    return RequestEnvelope.create(text, allowed_input_manifest_sha256="c" * 64)


class ContractProjectionTests(unittest.TestCase):
    def test_simple_literal_request_stays_compact_and_preserves_scope(self) -> None:
        item = envelope("Add one hole.")

        contract = derive_shadow_contract(item, (), None, {"questions": []})

        self.assertEqual(len(contract.clauses), 2)
        self.assertEqual(contract.clauses[0].source, "REQUEST")
        self.assertEqual(contract.clauses[0].source_text, item.request_text)
        self.assertEqual(contract.clauses[1].dimension, "PRESERVATION")

    def test_relational_scout_dimensions_are_retained_without_text_invention(self) -> None:
        item = envelope("Align the two brackets with the base plate.")
        scout = {
            "material_questions": [
                {
                    "dimension": "ENTITY_SET",
                    "statement": "Which two brackets form the requested set?",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": True,
                },
                {
                    "dimension": "ASSEMBLY_RELATIONSHIP",
                    "statement": "What alignment relationship is requested?",
                    "decision_materiality": "GEOMETRY_CHANGING",
                    "blocking": True,
                },
            ]
        }

        contract = derive_shadow_contract(item, (), scout, {"questions": []})

        dimensions = {clause.dimension for clause in contract.clauses}
        self.assertIn("ENTITY_SET", dimensions)
        self.assertIn("ASSEMBLY_RELATIONSHIP", dimensions)
        assumptions = [c for c in contract.clauses if c.source == "ASSUMPTION"]
        self.assertTrue(all(c.source_start is None for c in assumptions))

    def test_grounding_uses_exact_request_span_and_missing_dimensions_stay_unknown(self) -> None:
        text = "Chamfer the upper edge by 2 mm."
        item = envelope(text)
        grounded = GroundedClause(
            clause_id="g-000000",
            instruction_span=(0, 7),
            operation_intent="chamfer",
            target_type="edge",
            target_refs=("s-000000:edge:4:abc",),
            parameters=(),
            evidence_refs=("r-000001",),
            confidence=0.9,
        )

        contract = derive_shadow_contract(
            item, (grounded,), {"material_questions": []}, {"questions": []}
        )

        request_clauses = [c for c in contract.clauses if c.source == "REQUEST"]
        self.assertEqual(request_clauses[0].source_text, text[0:7])
        self.assertTrue(any(c.dimension == "UNKNOWN" for c in request_clauses))
        covered = set()
        for clause in request_clauses:
            covered.update(range(clause.source_start, clause.source_end))
        self.assertEqual(covered, set(range(len(text))))

    def test_malformed_scout_fallback_is_valid_and_shadow_only(self) -> None:
        item = envelope("Move the feature.")

        contract = derive_shadow_contract(
            item, (), {"material_questions": "invalid"}, {"questions": []}
        )
        projection = active_contract_projection(contract)
        metrics = shadow_contract_metrics(
            contract, request_text=item.request_text, legacy_question_state={"questions": []}
        )

        self.assertFalse(projection["authoritative"])
        self.assertIn("UNKNOWN", projection["unknown_dimensions"])
        self.assertEqual(metrics["source_span_coverage"], 1.0)
        self.assertGreater(metrics["serialized_characters"], 0)


if __name__ == "__main__":
    unittest.main()
