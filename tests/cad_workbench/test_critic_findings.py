from __future__ import annotations

import unittest

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.critic_findings import (
    apply_critic_review,
    build_inherited_finding_state,
    validate_finding_state,
)


def finding(*, blocking: bool = True, strength: str = "STRONGLY_IMPLIED"):
    return {
        "severity": "high",
        "category": "target",
        "description": "The selected surface may belong to the wrong component.",
        "suggested_check": "Compare component-level bounds and attachment behavior.",
        "blocking": blocking,
        "intent_strength": strength,
        "claim_requiring_resolution": "The edit targets the requested larger feature.",
        "unresolved_alternatives": ["rounded end", "long planar wall"],
        "required_resolution": "Provide evidence that discriminates the component referent.",
        "supporting_evidence": ["sc-000000"],
    }


def review(*, recommendation: str = "revise", findings=None, dispositions=None):
    return {
        "recommendation": recommendation,
        "findings": list(findings or []),
        "finding_dispositions": list(dispositions or []),
    }


class CriticFindingStateTests(unittest.TestCase):
    def test_new_findings_get_stable_ids_and_preserve_speculative_blocker(self) -> None:
        state = apply_critic_review(
            "cr-000000",
            build_inherited_finding_state([]),
            review(
                findings=[
                    finding(),
                    finding(blocking=True, strength="SPECULATIVE"),
                ]
            ),
        )

        self.assertEqual(
            [item["finding_id"] for item in state["findings"]],
            ["cr-000000-f-000", "cr-000000-f-001"],
        )
        self.assertTrue(state["findings"][0]["blocking"])
        self.assertTrue(state["findings"][1]["blocking"])
        self.assertEqual(
            [item["finding_id"] for item in state["open_blocking_findings"]],
            ["cr-000000-f-000", "cr-000000-f-001"],
        )

    def test_inherited_open_finding_requires_exactly_one_disposition(self) -> None:
        first = apply_critic_review(
            "cr-000000", build_inherited_finding_state([]), review(findings=[finding()])
        )

        with self.assertRaisesRegex(WorkbenchFailure, "critic_finding_disposition_required"):
            apply_critic_review("cr-000001", first, review())
        duplicate = {
            "finding_id": "cr-000000-f-000",
            "status": "OPEN",
            "rationale": "Still unresolved.",
            "evidence": ["cr-000001"],
            "replacement_finding_id": None,
        }
        with self.assertRaisesRegex(WorkbenchFailure, "critic_finding_disposition_required"):
            apply_critic_review(
                "cr-000001", first, review(dispositions=[duplicate, duplicate])
            )

    def test_closing_one_blocker_leaves_other_open(self) -> None:
        first = apply_critic_review(
            "cr-000000",
            build_inherited_finding_state([]),
            review(findings=[finding(), finding()]),
        )
        dispositions = [
            {
                "finding_id": "cr-000000-f-000",
                "status": "CLOSED",
                "rationale": "The component bounds resolve this referent.",
                "evidence": ["x-000001"],
                "replacement_finding_id": None,
            },
            {
                "finding_id": "cr-000000-f-001",
                "status": "OPEN",
                "rationale": "The axis ambiguity remains.",
                "evidence": ["cr-000001"],
                "replacement_finding_id": None,
            },
        ]

        second = apply_critic_review(
            "cr-000001", first, review(dispositions=dispositions)
        )

        self.assertEqual(
            [item["finding_id"] for item in second["open_blocking_findings"]],
            ["cr-000000-f-001"],
        )

    def test_finalize_with_open_blocker_is_rejected(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "critic_unresolved_findings"):
            apply_critic_review(
                "cr-000000",
                build_inherited_finding_state([]),
                review(recommendation="finalize", findings=[finding()]),
            )

    def test_finding_state_rejects_incomplete_open_blocker_projection(self) -> None:
        state = apply_critic_review(
            "cr-000000",
            build_inherited_finding_state([]),
            review(findings=[finding()]),
        )
        state["open_blocking_findings"] = []

        with self.assertRaisesRegex(
            WorkbenchFailure, "critic_invalid_finding_state"
        ):
            validate_finding_state(state)

    def test_superseded_requires_replacement_created_by_same_review(self) -> None:
        first = apply_critic_review(
            "cr-000000", build_inherited_finding_state([]), review(findings=[finding()])
        )
        disposition = {
            "finding_id": "cr-000000-f-000",
            "status": "SUPERSEDED",
            "rationale": "The concern is more precisely stated.",
            "evidence": ["cr-000001"],
            "replacement_finding_id": "cr-000001-f-999",
        }

        with self.assertRaisesRegex(WorkbenchFailure, "critic_invalid_disposition"):
            apply_critic_review(
                "cr-000001",
                first,
                review(findings=[finding()], dispositions=[disposition]),
            )

    def test_latest_artifact_state_is_inherited_across_snapshot_changes(self) -> None:
        state = apply_critic_review(
            "cr-000000", build_inherited_finding_state([]), review(findings=[finding()])
        )
        artifacts = [{"evidence_id": "cr-000000", "finding_state": state}]

        inherited = build_inherited_finding_state(artifacts)

        self.assertEqual(inherited, state)
        inherited["findings"][0]["description"] = "mutated"
        self.assertNotEqual(inherited, state)

    def test_finding_and_disposition_evidence_must_be_registered(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "critic_unknown_evidence"):
            apply_critic_review(
                "cr-000000",
                build_inherited_finding_state([]),
                review(findings=[finding()]),
                evidence_exists=lambda _: False,
            )


if __name__ == "__main__":
    unittest.main()
