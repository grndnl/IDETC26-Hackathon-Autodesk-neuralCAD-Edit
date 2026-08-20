from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from src.cad_workbench.contracts import WorkbenchFailure
from src.cad_workbench.edit_decision import (
    DecisionAlternative,
    DecisionClause,
    EditDecision,
    EditDecisionStore,
    MaterialChoice,
)


def literal_decision() -> EditDecision:
    return EditDecision(
        task_id="request-1",
        source_clauses=(
            DecisionClause(
                clause_id="clause-000",
                text="Add 0.2 mm chamfer to the hole edges.",
                materiality="GEOMETRY_CHANGING",
                explicit=True,
            ),
        ),
        target="hole edges",
        operation="chamfer",
        parameters=("distance=0.2 mm",),
        placement=None,
        orientation=None,
        extent="all referenced hole rims",
        feature_count=None,
        preservation=("preserve geometry outside the selected rims",),
        material_choices=(),
        evidence_ids=("s-000000",),
        limitations=(),
    )


def orientation_choice(*, confidence: str = "SPECULATIVE") -> MaterialChoice:
    return MaterialChoice(
        choice_id="choice-orientation",
        dimension="ORIENTATION",
        materiality="GEOMETRY_CHANGING",
        confidence=confidence,
        fixed_context=(
            ("target", "terminal face of the larger whistle body"),
            ("operation", "add annular hanging feature"),
            ("placement", "centered on terminal face"),
        ),
        alternatives=(
            DecisionAlternative("orientation-y", "Y axis", ("a-000001",)),
            DecisionAlternative("orientation-z", "Z axis", ("a-000001",)),
        ),
        selected_alternative_id="orientation-z",
        rationale="The back view best matches the existing design language.",
        evidence_ids=("a-000001",),
        limitations=("The text does not name an in-plane axis.",),
    )


class EditDecisionContractTests(unittest.TestCase):
    def test_literal_decision_round_trips_without_legacy_semantic_fields(self) -> None:
        decision = literal_decision()

        restored = EditDecision.from_data(decision.to_data())

        self.assertEqual(restored, decision)
        serialized = json.dumps(restored.to_data(), sort_keys=True)
        for legacy_name in ("questions", "findings", "obligations", "intent_ledger"):
            self.assertNotIn(legacy_name, serialized)

    def test_speculative_confidence_does_not_downgrade_materiality(self) -> None:
        choice = orientation_choice(confidence="SPECULATIVE")

        restored = MaterialChoice.from_data(choice.to_data())

        self.assertEqual(restored.confidence, "SPECULATIVE")
        self.assertEqual(restored.materiality, "GEOMETRY_CHANGING")

    def test_material_choice_cannot_be_labeled_advisory(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be GEOMETRY_CHANGING"):
            replace(orientation_choice(), materiality="ADVISORY")

    def test_nested_non_object_entries_are_rejected_not_silently_dropped(self) -> None:
        choice = orientation_choice().to_data()
        choice["alternatives"].append("not-an-object")
        with self.assertRaisesRegex(ValueError, "alternative must be an object"):
            MaterialChoice.from_data(choice)

        decision = literal_decision().to_data()
        decision["material_choices"] = ["not-an-object"]
        with self.assertRaisesRegex(ValueError, "material choice must be an object"):
            EditDecision.from_data(decision)

    def test_material_choice_rejects_duplicate_alternative_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "alternative IDs"):
            MaterialChoice(
                choice_id="choice-target",
                dimension="TARGET_ENTITY",
                materiality="GEOMETRY_CHANGING",
                confidence="UNCERTAIN",
                fixed_context=(("operation", "fillet"),),
                alternatives=(
                    DecisionAlternative("target-a", "left edge"),
                    DecisionAlternative("target-a", "right edge"),
                ),
                selected_alternative_id="target-a",
                rationale="Two edges are plausible.",
            )

    def test_material_choice_rejects_dimension_in_fixed_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "fixed context"):
            MaterialChoice(
                choice_id="choice-orientation",
                dimension="ORIENTATION",
                materiality="GEOMETRY_CHANGING",
                confidence="UNCERTAIN",
                fixed_context=(("orientation", "Y axis"),),
                alternatives=(
                    DecisionAlternative("orientation-y", "Y axis"),
                    DecisionAlternative("orientation-z", "Z axis"),
                ),
                selected_alternative_id="orientation-y",
                rationale="The choice must vary orientation only.",
            )

    def test_decision_rejects_empty_evidence_id(self) -> None:
        data = literal_decision().to_data()
        data["evidence_ids"] = ["   "]

        with self.assertRaisesRegex(ValueError, "evidence ID"):
            EditDecision.from_data(data)

    def test_decisions_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            literal_decision().target = "other edges"  # type: ignore[misc]

    def test_late_commitment_review_bindings_round_trip(self) -> None:
        decision = replace(
            literal_decision(),
            candidate_snapshot_id="s-000001",
            candidate_evidence_ids=("s-000001",),
            selection_review_id="sr-000000",
            verification_review_id="vr-000000",
            selected_trial_sha256="a" * 64,
        )

        self.assertEqual(EditDecision.from_data(decision.to_data()), decision)
        with self.assertRaisesRegex(ValueError, "selected_trial_sha256"):
            replace(decision, selected_trial_sha256="not-a-digest")

    def test_material_choice_caps_alternatives_at_four(self) -> None:
        choice = orientation_choice()
        with self.assertRaisesRegex(ValueError, "at most 4 alternatives"):
            replace(
                choice,
                alternatives=tuple(
                    DecisionAlternative(f"alternative-{index}", f"axis-{index}")
                    for index in range(5)
                ),
                selected_alternative_id="alternative-0",
            )

    def test_decision_caps_independent_material_dimensions_at_four(self) -> None:
        decision = literal_decision()
        with self.assertRaisesRegex(ValueError, "at most 4 material choices"):
            replace(
                decision,
                material_choices=tuple(
                    replace(orientation_choice(), choice_id=f"choice-{index}")
                    for index in range(5)
                ),
            )


class EditDecisionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "case"
        self.store = EditDecisionStore(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_register_writes_create_only_revision_and_current_pointer(self) -> None:
        revision = self.store.register(literal_decision(), source="solver")

        self.assertEqual(revision.revision_id, "d-000000")
        self.assertEqual(self.store.read(), literal_decision())
        current = json.loads(
            (self.root / "decisions/current.json").read_text(encoding="utf-8")
        )
        self.assertEqual(current["revision_id"], "d-000000")
        self.assertRegex(current["content_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            json.loads(
                (self.root / "decisions/events.jsonl").read_text(encoding="utf-8")
            )["kind"],
            "edit_decision_registered",
        )

    def test_bind_candidate_creates_new_revision_without_mutating_original(self) -> None:
        first = self.store.register(literal_decision(), source="solver")

        second = self.store.bind_candidate(
            first.revision_id,
            snapshot_id="s-000001",
            evidence_ids=("s-000001", "a-000002"),
        )

        self.assertEqual(second.revision_id, "d-000001")
        self.assertIsNone(self.store.read(first.revision_id).candidate_snapshot_id)
        bound = self.store.read(second.revision_id)
        self.assertEqual(bound.candidate_snapshot_id, "s-000001")
        self.assertEqual(bound.candidate_evidence_ids, ("s-000001", "a-000002"))

    def test_read_rejects_tampered_revision(self) -> None:
        revision = self.store.register(literal_decision(), source="solver")
        path = self.root / f"decisions/revisions/{revision.revision_id}/decision.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["target"] = "tampered target"
        path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaisesRegex(WorkbenchFailure, "edit_decision_digest_mismatch"):
            self.store.read(revision.revision_id)


if __name__ == "__main__":
    unittest.main()
