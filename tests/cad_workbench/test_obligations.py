from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.obligations import DecisionObligation, ObligationStore


def open_obligation(
    obligation_id: str = "o-000001",
    *,
    candidate: str | None = "s-000001",
    dimension: str = "ORIENTATION",
    alternatives: tuple[str, ...] = ("axis-x", "axis-y"),
) -> DecisionObligation:
    return DecisionObligation.open(
        obligation_id=obligation_id,
        clause_ids=("request-whole-000000",),
        dimension=dimension,
        materiality="GEOMETRY_CHANGING",
        candidate_snapshot_id=candidate,
        alternatives=alternatives,
    )


class ObligationStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ObligationStore.initialize(self.root)
        self.store.add(open_obligation())
        self.kernel = {
            "e-kernel": {
                "grade": "KERNEL",
                "candidate_snapshot_id": "s-000001",
            }
        }

    def test_exact_selection_and_complete_rejection_resolve(self) -> None:
        resolved = self.store.resolve(
            "o-000001",
            candidate_snapshot_id="s-000001",
            selected_alternative_id="axis-x",
            rejected_alternative_ids=("axis-y",),
            evidence_ids=("e-kernel",),
            attempted_evidence_ids=("e-kernel",),
            evidence_grade="KERNEL",
            evidence_catalog=self.kernel,
        )

        self.assertEqual(resolved.status, "RESOLVED")
        self.assertEqual(resolved.selected_alternative_id, "axis-x")
        self.assertEqual(resolved.rejected_alternative_ids, ("axis-y",))

    def test_complete_rejection_without_selection_resolves(self) -> None:
        resolved = self.store.resolve(
            "o-000001",
            candidate_snapshot_id="s-000001",
            selected_alternative_id=None,
            rejected_alternative_ids=("axis-x", "axis-y"),
            evidence_ids=("e-kernel",),
            attempted_evidence_ids=("e-kernel",),
            evidence_grade="KERNEL",
            evidence_catalog=self.kernel,
        )

        self.assertEqual(resolved.status, "RESOLVED")

    def test_stale_candidate_missing_evidence_and_wrong_authority_fail(self) -> None:
        cases = (
            (
                {"candidate_snapshot_id": "s-000002", "evidence_catalog": self.kernel},
                "obligation_candidate_mismatch",
            ),
            (
                {"evidence_ids": (), "evidence_catalog": self.kernel},
                "obligation_evidence_required",
            ),
            (
                {
                    "evidence_grade": "ARTIFACT",
                    "evidence_catalog": self.kernel,
                },
                "obligation_evidence_authority",
            ),
        )
        defaults = {
            "candidate_snapshot_id": "s-000001",
            "selected_alternative_id": "axis-x",
            "rejected_alternative_ids": ("axis-y",),
            "evidence_ids": ("e-kernel",),
            "attempted_evidence_ids": ("e-kernel",),
            "evidence_grade": "KERNEL",
            "evidence_catalog": self.kernel,
        }
        for changes, code in cases:
            with self.subTest(code=code):
                arguments = {**defaults, **changes}
                with self.assertRaisesRegex(WorkbenchFailure, code):
                    self.store.resolve("o-000001", **arguments)

    def test_dangling_supersession_is_rejected(self) -> None:
        with self.assertRaisesRegex(WorkbenchFailure, "obligation_supersession"):
            self.store.supersede("o-000001", superseded_by="o-missing")

    def test_unknown_is_open_and_blocking_by_default(self) -> None:
        unknown = DecisionObligation.open(
            obligation_id="o-unknown",
            clause_ids=("unparsed-000000",),
            dimension="UNKNOWN",
            materiality="GEOMETRY_CHANGING",
            candidate_snapshot_id="s-000001",
            alternatives=(),
        )

        self.store.add(unknown)

        self.assertIn("o-unknown", {item.obligation_id for item in self.store.open()})

    def test_candidate_change_reopens_without_explicit_equivalence(self) -> None:
        self.store.resolve(
            "o-000001",
            candidate_snapshot_id="s-000001",
            selected_alternative_id="axis-x",
            rejected_alternative_ids=("axis-y",),
            evidence_ids=("e-kernel",),
            attempted_evidence_ids=("e-kernel",),
            evidence_grade="KERNEL",
            evidence_catalog=self.kernel,
        )

        reopened = self.store.retarget("s-000002")

        item = next(x for x in reopened if x.obligation_id == "o-000001")
        self.assertEqual(item.status, "OPEN")
        self.assertEqual(item.candidate_snapshot_id, "s-000002")
        self.assertIn("e-kernel", item.attempted_evidence_ids)

    def test_explicit_equivalence_preserves_resolution(self) -> None:
        self.store.resolve(
            "o-000001",
            candidate_snapshot_id="s-000001",
            selected_alternative_id="axis-x",
            rejected_alternative_ids=("axis-y",),
            evidence_ids=("e-kernel",),
            attempted_evidence_ids=("e-kernel",),
            evidence_grade="KERNEL",
            evidence_catalog=self.kernel,
        )

        retained = self.store.retarget(
            "s-000002",
            equivalence_evidence={
                "observation_type": "candidate_equivalence",
                "candidate_snapshot_ids": ["s-000001", "s-000002"],
            },
        )

        item = next(x for x in retained if x.obligation_id == "o-000001")
        self.assertEqual(item.status, "RESOLVED")

    def test_critic_addition_and_resolution_are_atomic(self) -> None:
        added = open_obligation("o-critic", dimension="TARGET_ENTITY")
        before = self.store.current

        with self.assertRaisesRegex(WorkbenchFailure, "obligation_evidence_required"):
            self.store.apply_transaction(
                additions=(added,),
                resolutions=(
                    {
                        "obligation_id": "o-000001",
                        "candidate_snapshot_id": "s-000001",
                        "selected_alternative_id": "axis-x",
                        "rejected_alternative_ids": ("axis-y",),
                        "evidence_ids": (),
                        "attempted_evidence_ids": (),
                        "evidence_grade": "KERNEL",
                    },
                ),
                evidence_catalog=self.kernel,
                authority="critic",
            )

        self.assertEqual(self.store.current, before)
        self.assertNotIn("o-critic", {item.obligation_id for item in self.store.current})

    def test_prepared_critic_transaction_can_commit_and_roll_back(self) -> None:
        before = self.store.current
        prepared = self.store.prepare_transaction(
            additions=(),
            resolutions=(
                {
                    "obligation_id": "o-000001",
                    "candidate_snapshot_id": "s-000001",
                    "selected_alternative_id": "axis-x",
                    "rejected_alternative_ids": ("axis-y",),
                    "evidence_ids": ("e-kernel",),
                    "attempted_evidence_ids": ("e-kernel",),
                    "evidence_grade": "KERNEL",
                },
            ),
            evidence_catalog=self.kernel,
            authority="critic",
        )

        self.assertEqual(self.store.current, before)
        committed = self.store.commit_prepared(prepared)
        self.assertEqual(committed[0].status, "RESOLVED")
        self.store.rollback_committed(prepared)
        self.assertEqual(self.store.current, before)

    def test_authoritative_merge_never_lets_legacy_projection_close_item(self) -> None:
        self.store.resolve(
            "o-000001",
            candidate_snapshot_id="s-000001",
            selected_alternative_id="axis-x",
            rejected_alternative_ids=("axis-y",),
            evidence_ids=("e-kernel",),
            attempted_evidence_ids=("e-kernel",),
            evidence_grade="KERNEL",
            evidence_catalog=self.kernel,
        )
        legacy_open = open_obligation()
        legacy_claimed_closed = DecisionObligation(
            **{
                **open_obligation("o-new", dimension="TARGET_ENTITY").to_data(),
                "clause_ids": ("request-whole-000000",),
                "alternatives": (),
                "status": "RESOLVED",
                "selected_alternative_id": None,
                "rejected_alternative_ids": (),
                "evidence_ids": ("legacy",),
                "attempted_evidence_ids": (),
                "evidence_grade": "MODEL_JUDGMENT",
            }
        )

        merged = self.store.merge_projection(
            (legacy_open, legacy_claimed_closed), candidate_snapshot_id="s-000001"
        )

        existing = next(x for x in merged if x.obligation_id == "o-000001")
        imported = next(x for x in merged if x.obligation_id == "o-new")
        self.assertEqual(existing.status, "RESOLVED")
        self.assertEqual(imported.status, "OPEN")
        self.assertIn("legacy", imported.attempted_evidence_ids)

    def test_revisions_are_create_only_and_hash_checked(self) -> None:
        current = self.root / "obligations/shadow/current.json"
        wrapper = json.loads(current.read_text(encoding="utf-8"))
        wrapper["payload"]["obligations"][0]["status"] = "RESOLVED"
        current.write_text(json.dumps(wrapper), encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "integrity"):
            self.store.read_current()


if __name__ == "__main__":
    unittest.main()
