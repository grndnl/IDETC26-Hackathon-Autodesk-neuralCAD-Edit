from __future__ import annotations

import unittest

from src.cad_workbench.clause_verifier import ClauseCheck
from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.finalization_authority import (
    eligible_for_unverified_selection,
    evaluate_finalization,
    unverified_selection_eligibility,
)
from src.cad_workbench.obligations import DecisionObligation
from src.cad_workbench.request_contract import RequestClause


DIMENSIONS = (
    "TARGET_COMPONENT",
    "TARGET_ENTITY",
    "ENTITY_SET",
    "FEATURE_COUNT",
    "OPERATION_TYPE",
    "DIMENSION_VALUE",
    "UNITS",
    "PLACEMENT",
    "ORIENTATION",
    "CONSTRUCTION_FRAME",
    "ASSEMBLY_RELATIONSHIP",
    "PATTERN",
    "CORRESPONDENCE",
    "PRESERVATION",
    "FUNCTIONAL_OUTCOME",
    "UNKNOWN",
)


def clause(dimension: str) -> RequestClause:
    return RequestClause(
        f"c-{dimension.lower()}",
        "ASSUMPTION",
        None,
        None,
        "",
        dimension,
        f"synthetic {dimension}",
        "GEOMETRY_CHANGING",
    )


def obligation(item: RequestClause, *, status: str = "RESOLVED") -> DecisionObligation:
    alternatives = ("candidate-a", "candidate-b")
    selected = "candidate-a" if status != "OPEN" else None
    return DecisionObligation(
        obligation_id=f"o-{item.clause_id}",
        clause_ids=(item.clause_id,),
        dimension=item.dimension,
        materiality=item.materiality,
        candidate_snapshot_id="s-000002",
        alternatives=alternatives,
        status=status,
        selected_alternative_id=selected,
        rejected_alternative_ids=("candidate-b",) if status != "OPEN" else (),
        evidence_ids=("cr-000001",) if status != "OPEN" else (),
        attempted_evidence_ids=("cmp-000001",),
        evidence_grade="MODEL_JUDGMENT" if status != "OPEN" else None,
        superseded_by=None,
    )


def unknown_check(item: RequestClause) -> ClauseCheck:
    return ClauseCheck(
        item.clause_id,
        "s-000002",
        "UNKNOWN",
        "MODEL_JUDGMENT",
        (),
        ("no deterministic check",),
    )


class FinalizationAuthorityTests(unittest.TestCase):
    def test_every_request_dimension_uses_the_same_obligation_gate(self) -> None:
        for dimension in DIMENSIONS:
            with self.subTest(dimension=dimension):
                item = clause(dimension)
                decision = evaluate_finalization(
                    candidate_snapshot_id="s-000002",
                    run_mode="strict",
                    clauses=(item,),
                    checks=(unknown_check(item),),
                    obligations=(obligation(item),),
                    critic_evidence_id="cr-000001",
                    critic_recommendation="finalize",
                )
                self.assertEqual(decision.outcome, "VERIFIED")

    def test_legacy_finalize_recommendation_without_obligation_coverage_blocks(self) -> None:
        item = clause("TARGET_ENTITY")

        with self.assertRaisesRegex(WorkbenchFailure, "missing_decision_obligation"):
            evaluate_finalization(
                candidate_snapshot_id="s-000002",
                run_mode="strict",
                clauses=(item,),
                checks=(unknown_check(item),),
                obligations=(),
                critic_evidence_id="cr-000001",
                critic_recommendation="finalize",
            )

    def test_strict_blocks_open_obligation_and_submission_is_guarded(self) -> None:
        eligible = clause("ORIENTATION")
        open_item = obligation(eligible, status="OPEN")
        with self.assertRaisesRegex(WorkbenchFailure, "unresolved_decision_obligations"):
            evaluate_finalization(
                candidate_snapshot_id="s-000002",
                run_mode="strict",
                clauses=(eligible,),
                checks=(unknown_check(eligible),),
                obligations=(open_item,),
                critic_evidence_id="cr-000001",
                critic_recommendation="finalize",
            )

        unverified = obligation(eligible, status="UNVERIFIED_SELECTION")
        decision = evaluate_finalization(
            candidate_snapshot_id="s-000002",
            run_mode="submission",
            clauses=(eligible,),
            checks=(unknown_check(eligible),),
            obligations=(unverified,),
            critic_evidence_id="cr-000001",
            critic_recommendation="select_unverified",
            critic_limitations={
                unverified.obligation_id: ("axis remains visually ambiguous",)
            },
        )
        self.assertEqual(decision.outcome, "UNVERIFIED_SELECTION")
        self.assertEqual(decision.unresolved_obligation_ids, (unverified.obligation_id,))
        self.assertIn("axis remains visually ambiguous", decision.limitations)
        self.assertEqual(
            decision.unverified_selections[0]["selected_alternative_id"],
            "candidate-a",
        )

    def test_measurable_and_preservation_uncertainty_cannot_be_selected_unverified(self) -> None:
        for dimension in ("DIMENSION_VALUE", "UNITS", "FEATURE_COUNT", "PRESERVATION"):
            with self.subTest(dimension=dimension):
                item = obligation(clause(dimension), status="OPEN")
                self.assertFalse(eligible_for_unverified_selection(item))

    def test_nonnumeric_feature_count_can_be_selected_but_literal_count_cannot(self) -> None:
        nonnumeric = clause("FEATURE_COUNT")
        prospective = obligation(nonnumeric, status="UNVERIFIED_SELECTION")
        eligible, reasons = unverified_selection_eligibility(
            prospective, (nonnumeric,), (unknown_check(nonnumeric),)
        )
        self.assertTrue(eligible, reasons)

        text = "Add three holes."
        numeric = RequestClause(
            "c-count",
            "REQUEST",
            0,
            len(text),
            text,
            "FEATURE_COUNT",
            text,
            "GEOMETRY_CHANGING",
        )
        numeric_obligation = DecisionObligation(
            **{
                **prospective.to_data(),
                "clause_ids": (numeric.clause_id,),
                "alternatives": prospective.alternatives,
                "rejected_alternative_ids": prospective.rejected_alternative_ids,
                "evidence_ids": prospective.evidence_ids,
                "attempted_evidence_ids": prospective.attempted_evidence_ids,
            }
        )
        eligible, reasons = unverified_selection_eligibility(
            numeric_obligation, (numeric,), (unknown_check(numeric),)
        )
        self.assertFalse(eligible)
        self.assertIn("explicit_numeric_feature_count", reasons)

    def test_open_advisory_obligation_does_not_block_materially_resolved_candidate(self) -> None:
        material_clause = clause("TARGET_ENTITY")
        advisory_clause = RequestClause(
            "c-style",
            "ASSUMPTION",
            None,
            None,
            "",
            "PLACEMENT",
            "aesthetic centering preference",
            "LOW_IMPACT",
        )
        advisory = DecisionObligation(
            **{
                **obligation(advisory_clause, status="OPEN").to_data(),
                "clause_ids": (advisory_clause.clause_id,),
                "alternatives": (),
                "rejected_alternative_ids": (),
                "evidence_ids": (),
                "attempted_evidence_ids": ("r-1",),
            }
        )

        decision = evaluate_finalization(
            candidate_snapshot_id="s-000002",
            run_mode="strict",
            clauses=(material_clause, advisory_clause),
            checks=(unknown_check(material_clause), unknown_check(advisory_clause)),
            obligations=(obligation(material_clause), advisory),
            critic_evidence_id="cr-000001",
            critic_recommendation="finalize",
        )

        self.assertEqual(decision.outcome, "VERIFIED")

    def test_stale_candidate_or_failed_clause_blocks(self) -> None:
        item = clause("TARGET_ENTITY")
        stale = DecisionObligation(
            **{
                **obligation(item).to_data(),
                "clause_ids": (item.clause_id,),
                "alternatives": (),
                "selected_alternative_id": None,
                "rejected_alternative_ids": (),
                "evidence_ids": ("cr-000001",),
                "attempted_evidence_ids": ("r-1",),
                "candidate_snapshot_id": "s-old",
            }
        )
        with self.assertRaisesRegex(WorkbenchFailure, "obligation_candidate_mismatch"):
            evaluate_finalization(
                candidate_snapshot_id="s-000002",
                run_mode="strict",
                clauses=(item,),
                checks=(unknown_check(item),),
                obligations=(stale,),
                critic_evidence_id="cr-000001",
                critic_recommendation="finalize",
            )
        failed = ClauseCheck(
            item.clause_id,
            "s-000002",
            "FAIL",
            "KERNEL",
            ("m-1",),
            (),
        )
        with self.assertRaisesRegex(WorkbenchFailure, "request_clause_failed"):
            evaluate_finalization(
                candidate_snapshot_id="s-000002",
                run_mode="strict",
                clauses=(item,),
                checks=(failed,),
                obligations=(obligation(item),),
                critic_evidence_id="cr-000001",
                critic_recommendation="finalize",
            )


if __name__ == "__main__":
    unittest.main()
