from __future__ import annotations

import unittest

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.critic_decision import normalize_critic_decision
from src.cad_workbench.critic_findings import (
    apply_critic_review,
    build_inherited_finding_state,
)
from src.cad_workbench.obligations import DecisionObligation


def question() -> dict[str, object]:
    return {
        "question_id": "q-target",
        "alternatives": [
            {"alternative_id": "target-a"},
            {"alternative_id": "target-b"},
        ],
    }


def obligation() -> DecisionObligation:
    return DecisionObligation.open(
        obligation_id="o-target",
        clause_ids=("c-target",),
        dimension="TARGET_ENTITY",
        materiality="GEOMETRY_CHANGING",
        candidate_snapshot_id="s-000001",
        alternatives=("target-a", "target-b"),
        attempted_evidence_ids=("atlas-1",),
    )


def inherited_finding_state() -> dict[str, object]:
    return apply_critic_review(
        "cr-000000",
        build_inherited_finding_state([]),
        {
            "recommendation": "revise",
            "findings": [
                {
                    "severity": "high",
                    "category": "target",
                    "description": "The target remains ambiguous.",
                    "suggested_check": "Compare both target regions.",
                    "blocking": True,
                    "intent_strength": "STRONGLY_IMPLIED",
                    "claim_requiring_resolution": "The requested target is selected.",
                    "unresolved_alternatives": ["target-a", "target-b"],
                    "required_resolution": "Select one target using registered evidence.",
                    "supporting_evidence": ["atlas-1"],
                }
            ],
            "finding_dispositions": [],
        },
        evidence_exists=lambda value: value == "atlas-1",
    )


def decision(*, status: str = "open") -> dict[str, object]:
    selected = "target-a" if status != "open" else None
    return {
        "verdict": "investigate" if status == "open" else "finalize",
        "summary": "The target evidence was independently reviewed.",
        "findings": [],
        "decisions": [
            {
                "subject_id": "q-target",
                "status": status,
                "selected_alternative_id": selected,
                "evidence_ids": ["atlas-1"],
                "attempted_evidence_ids": ["measure-1"],
                "limitations": ["The views do not fully discriminate the targets."],
                "rationale": "The available views favor target A but are not conclusive.",
            },
            {
                "subject_id": "o-target",
                "status": status,
                "selected_alternative_id": selected,
                "evidence_ids": ["atlas-1"],
                "attempted_evidence_ids": ["measure-1"],
                "limitations": ["The views do not fully discriminate the targets."],
                "rationale": "The available views favor target A but are not conclusive.",
            },
            {
                "subject_id": "cr-000000-f-000",
                "status": status,
                "selected_alternative_id": None,
                "evidence_ids": ["atlas-1"],
                "attempted_evidence_ids": ["measure-1"],
                "limitations": ["The target remains uncertain."],
                "rationale": "The target ambiguity remains material.",
            },
        ],
    }


class CriticDecisionNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = {
            "atlas-1": {
                "grade": "ARTIFACT",
                "candidate_snapshot_id": "s-000001",
            },
            "measure-1": {
                "grade": "KERNEL",
                "candidate_snapshot_id": "s-000001",
            },
            "cr-000001": {
                "grade": "MODEL_JUDGMENT",
                "candidate_snapshot_id": "s-000001",
            },
        }

    def normalize(self, value: dict[str, object]) -> dict[str, object]:
        return normalize_critic_decision(
            decision=value,
            candidate_snapshot_id="s-000001",
            critic_evidence_id="cr-000001",
            inherited_finding_state=inherited_finding_state(),
            questions=(question(),),
            obligations=(obligation(),),
            evidence_catalog=self.catalog,
        )

    def test_open_decision_moves_claimed_evidence_to_attempts(self) -> None:
        review = self.normalize(decision())

        question_disposition = review["question_dispositions"][0]
        self.assertEqual(question_disposition["status"], "OPEN")
        self.assertIsNone(question_disposition["selected_alternative_id"])
        self.assertEqual(question_disposition["rejected_alternative_ids"], [])
        self.assertEqual(question_disposition["evidence_ids"], [])

        obligation_disposition = review["obligation_dispositions"][0]
        self.assertEqual(obligation_disposition["status"], "OPEN")
        self.assertIsNone(obligation_disposition["selected_alternative_id"])
        self.assertEqual(obligation_disposition["rejected_alternative_ids"], [])
        self.assertEqual(obligation_disposition["evidence_ids"], [])
        self.assertEqual(
            obligation_disposition["attempted_evidence_ids"],
            ["measure-1", "atlas-1"],
        )

        finding_disposition = review["finding_dispositions"][0]
        self.assertEqual(finding_disposition["status"], "OPEN")
        self.assertEqual(finding_disposition["evidence"], ["atlas-1"])

    def test_resolved_decision_computes_complement_and_evidence_grade(self) -> None:
        review = self.normalize(decision(status="resolved"))

        question_disposition = review["question_dispositions"][0]
        self.assertEqual(question_disposition["status"], "CLOSED")
        self.assertEqual(question_disposition["selected_alternative_id"], "target-a")
        self.assertEqual(question_disposition["rejected_alternative_ids"], ["target-b"])

        obligation_disposition = review["obligation_dispositions"][0]
        self.assertEqual(obligation_disposition["status"], "RESOLVED")
        self.assertEqual(obligation_disposition["evidence_grade"], "ARTIFACT")
        self.assertEqual(obligation_disposition["rejected_alternative_ids"], ["target-b"])

        finding_disposition = review["finding_dispositions"][0]
        self.assertEqual(finding_disposition["status"], "CLOSED")

    def test_unverified_decision_closes_legacy_question_but_marks_obligation(self) -> None:
        value = decision(status="unverified")
        value["verdict"] = "select_unverified"
        review = self.normalize(value)

        self.assertEqual(review["question_dispositions"][0]["status"], "CLOSED")
        self.assertEqual(
            review["obligation_dispositions"][0]["status"],
            "UNVERIFIED_SELECTION",
        )
        self.assertTrue(review["obligation_dispositions"][0]["limitations"])

    def test_missing_subject_decisions_default_open_instead_of_rejecting_json(self) -> None:
        value = decision()
        value["decisions"] = []
        review = self.normalize(value)

        self.assertEqual(review["question_dispositions"][0]["status"], "OPEN")
        self.assertEqual(review["obligation_dispositions"][0]["status"], "OPEN")
        self.assertEqual(review["finding_dispositions"][0]["status"], "OPEN")

    def test_unknown_subject_or_evidence_is_rejected_at_boundary(self) -> None:
        unknown_subject = decision()
        unknown_subject["decisions"][0]["subject_id"] = "q-unknown"
        with self.assertRaisesRegex(WorkbenchFailure, "critic_unknown_subject"):
            self.normalize(unknown_subject)

        unknown_evidence = decision(status="resolved")
        unknown_evidence["decisions"][0]["evidence_ids"] = ["missing"]
        with self.assertRaisesRegex(WorkbenchFailure, "critic_unknown_evidence"):
            self.normalize(unknown_evidence)

    def test_new_finding_fields_are_derived_by_harness(self) -> None:
        value = decision()
        value["findings"] = [
            {
                "severity": "medium",
                "category": "preservation",
                "description": "An unrelated rim may have changed.",
                "blocking": True,
                "evidence_ids": ["atlas-1"],
            }
        ]
        review = self.normalize(value)

        finding = review["findings"][0]
        self.assertEqual(finding["supporting_evidence"], ["atlas-1"])
        self.assertEqual(
            finding["claim_requiring_resolution"],
            "An unrelated rim may have changed.",
        )
        self.assertTrue(finding["suggested_check"])

    def test_critic_self_reference_is_replaced_where_prior_registration_is_required(
        self,
    ) -> None:
        value = decision(status="resolved")
        value["decisions"][0]["evidence_ids"] = ["cr-000001"]
        value["decisions"][2]["evidence_ids"] = ["cr-000001"]
        value["findings"] = [
            {
                "severity": "low",
                "category": "evidence",
                "description": "The conclusion depends on critic judgment.",
                "blocking": False,
                "evidence_ids": ["cr-000001"],
            }
        ]

        review = self.normalize(value)

        self.assertEqual(review["question_dispositions"][0]["evidence_ids"], ["atlas-1"])
        self.assertEqual(review["finding_dispositions"][0]["evidence"], ["atlas-1"])
        self.assertEqual(review["findings"][0]["supporting_evidence"], ["atlas-1"])


if __name__ == "__main__":
    unittest.main()
